"""
V2 — Entrenamiento de un MLP sobre Fashion-MNIST con Paralelismo de Datos
en Memoria Compartida (multiprocessing + SharedMemory + Barrier).

Alineado 100% con la línea base oficial `mlp_v1_secuencial.py`:
  - Misma inicialización (`np.random.RandomState(semilla)`), mismas semillas
    por defecto `SEMILLAS = (42, 43, 44, 45, 46)`, misma función de pérdida
    LogSumExp exacta y misma exactitud en prueba.
  - Control estricto de BLAS a 1 hilo por proceso (`OMP/OPENBLAS/MKL_NUM_THREADS=1`
    + `threadpoolctl.threadpool_limits(limits=1)`).

Diseño paralelo (Método de Foster / PCAM):
1. Particionamiento: cada mini-lote de tamaño B se divide en `p` sub-lotes disjuntos.
2. Comunicación: dataset y parámetros en POSIX `SharedMemory` (cero copias / cero pickle);
   gradientes locales escritos directamente en `grads_2d[rank, :]`, seguidos de
   Barrera 1 + All-Reduce por bloques + SGD + Barrera 2.
3. Aglomeración: trabajadores persistentes (SPMD) + alineación a líneas de caché de 64 B.
4. Mapeo: 1 proceso por núcleo físico/lógico (rank 0 en el coordinador) con 1 hilo BLAS.
"""

from __future__ import annotations
import os

# Limitar hilos internos de BLAS ANTES de importar NumPy (idéntico a V1)
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"

import argparse
from contextlib import nullcontext
import inspect
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import time
import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from dataset import load_fashion_mnist
from mlp_core import (
    build_param_layout,
    evaluate_model,
    flops_per_epoch,
    forward_backward_shard,
    init_parameters,
    parse_layers,
    unpack_views,
)

_SHM_SUPPORTS_TRACK = "track" in inspect.signature(SharedMemory.__init__).parameters

DEFAULT_SEEDS = (42, 43, 44, 45, 46)

PRESETS = {
    # 100% idéntico a la línea base oficial mlp_v1_secuencial.py
    "v1_base": {
        "layers": "784,128,10",
        "batch_size": 128,
        "lr": 0.01,
        "momentum": 0.0,
        "init": "normal001",
        "dtype": "float64",
        "epochs": 5,
    },
    # Misma red de 1 capa oculta de V1 escalando tamaño del problema (oculta + batch)
    "v1_512": {
        "layers": "784,512,10",
        "batch_size": 512,
        "lr": 0.01,
        "momentum": 0.0,
        "init": "normal001",
        "dtype": "float64",
        "epochs": 5,
    },
    "v1_1024": {
        "layers": "784,1024,10",
        "batch_size": 512,
        "lr": 0.01,
        "momentum": 0.0,
        "init": "normal001",
        "dtype": "float64",
        "epochs": 5,
    },
    "v1_2048": {
        "layers": "784,2048,10",
        "batch_size": 512,
        "lr": 0.01,
        "momentum": 0.0,
        "init": "normal001",
        "dtype": "float64",
        "epochs": 5,
    },
    # Arquitecturas de 2 capas ocultas (Propuesta.md)
    "chico": {
        "layers": "784,256,128,10",
        "batch_size": 256,
        "lr": 0.05,
        "momentum": 0.9,
        "init": "he",
        "dtype": "float32",
        "epochs": 5,
    },
    "mediano": {
        "layers": "784,1024,512,10",
        "batch_size": 512,
        "lr": 0.05,
        "momentum": 0.9,
        "init": "he",
        "dtype": "float32",
        "epochs": 5,
    },
    "propuesta": {
        "layers": "784,2048,1024,10",
        "batch_size": 512,
        "lr": 0.05,
        "momentum": 0.9,
        "init": "he",
        "dtype": "float32",
        "epochs": 5,
    },
}


def _open_existing_shm(name: str) -> SharedMemory:
    """Abre un bloque SharedMemory existente sin registrarlo para borrado en procesos hijos."""
    if _SHM_SUPPORTS_TRACK:
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    try:
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        pass
    return shm


def _cache_aligned_slice(total_elems: int, itemsize: int, rank: int, num_workers: int) -> tuple[int, int]:
    """
    Divide [0, total_elems) en `num_workers` bloques disjuntos alineados a líneas
    de caché de 64 bytes para evitar false sharing durante la actualización paralela.
    """
    elems_per_line = max(1, 64 // itemsize)
    num_lines = (total_elems + elems_per_line - 1) // elems_per_line
    q, rem = divmod(num_lines, num_workers)
    line_start = rank * q + min(rank, rem)
    line_end = line_start + q + (1 if rank < rem else 0)
    start = min(total_elems, line_start * elems_per_line)
    end = min(total_elems, line_end * elems_per_line)
    return start, end


def _worker_spmd(
    rank: int,
    num_workers: int,
    run_seeds: list[int],
    cfg: dict,
    shm_names: dict[str, str],
    barrier,
) -> None:
    """
    Bucle SPMD (Single Program, Multiple Data) ejecutado por los `p` trabajadores.
    """
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[_var] = "1"

    dtype = np.dtype(cfg["dtype"])
    n_samples = cfg["n_samples"]
    n_features = cfg["n_features"]
    layer_sizes = cfg["layer_sizes"]
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    lr = dtype.type(cfg["lr"])
    momentum = dtype.type(cfg["momentum"])
    init_mode = cfg["init_mode"]
    shuffle = cfg["shuffle"]
    total_runs = len(run_seeds)

    layout, total_params = build_param_layout(layer_sizes)
    padded_params = cfg["padded_params"]
    blas_ctx = threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()

    opened_shms = []
    try:
        with blas_ctx:
            def attach(key: str) -> SharedMemory:
                if rank == 0 and "local_shms" in cfg:
                    return cfg["local_shms"][key]
                s = _open_existing_shm(shm_names[key])
                opened_shms.append(s)
                return s

            shm_x = attach("X")
            shm_y = attach("y")
            shm_params = attach("params")
            shm_vel = attach("vel")
            shm_grads = attach("grads")
            shm_perm = attach("perm")
            shm_losses = attach("losses")
            shm_epoch_losses = attach("epoch_losses")
            shm_stats = attach("stats")
            shm_eval = attach("eval_metrics")

            X_train = np.ndarray((n_samples, n_features), dtype=dtype, buffer=shm_x.buf)
            y_train = np.ndarray((n_samples,), dtype=np.int64, buffer=shm_y.buf)
            params = np.ndarray((total_params,), dtype=dtype, buffer=shm_params.buf)
            vel = np.ndarray((total_params,), dtype=dtype, buffer=shm_vel.buf)
            grads_2d = np.ndarray((num_workers, padded_params), dtype=dtype, buffer=shm_grads.buf)
            perm = np.ndarray((n_samples,), dtype=np.int64, buffer=shm_perm.buf)
            worker_losses = np.ndarray((num_workers,), dtype=np.float64, buffer=shm_losses.buf)
            epoch_losses = np.ndarray((total_runs, epochs), dtype=np.float64, buffer=shm_epoch_losses.buf)
            # stats: [t_wall, t_compute, t_sync_update, t_cpu]
            stats = np.ndarray((total_runs, num_workers, 4), dtype=np.float64, buffer=shm_stats.buf)
            # eval_metrics: [test_acc, test_loss] por corrida (llenado por rank 0 si se pasó X_test)
            eval_metrics = np.ndarray((total_runs, 2), dtype=np.float64, buffer=shm_eval.buf)

            W_views, b_views = unpack_views(params, layout)
            dW_views_r, db_views_r = unpack_views(grads_2d[rank, :total_params], layout)

            # Bloque de parámetros asignado a este trabajador (alineado a 64 bytes)
            p_start, p_end = _cache_aligned_slice(total_params, dtype.itemsize, rank, num_workers)
            slice_len = p_end - p_start
            acc_buf = np.empty(slice_len, dtype=dtype)
            params_slice = params[p_start:p_end]
            vel_slice = vel[p_start:p_end]

            for run_idx, run_seed in enumerate(run_seeds):
                # Inicializar exactamente con la semilla de esta repetición (como V1)
                if rank == 0:
                    init_vec = init_parameters(
                        layer_sizes, seed=run_seed, init_mode=init_mode, dtype=dtype
                    )
                    np.copyto(params, init_vec)
                    vel.fill(0.0)
                    if not shuffle:
                        perm[:] = np.arange(n_samples, dtype=np.int64)
                    rng_shuf = np.random.default_rng(run_seed)

                barrier.wait()

                t_comp_total = 0.0
                t_sync_total = 0.0
                t_cpu_0 = time.process_time()
                t_wall_0 = time.perf_counter()

                for ep in range(epochs):
                    if shuffle:
                        if rank == 0:
                            perm[:] = rng_shuf.permutation(n_samples)
                        barrier.wait()

                    ep_loss_sum_local = 0.0

                    for b_start in range(0, n_samples, batch_size):
                        actual_b = min(batch_size, n_samples - b_start)

                        # Particionamiento balanceado del mini-lote entre los `p` procesos
                        q, rem = divmod(actual_b, num_workers)
                        sub_offset = b_start + rank * q + min(rank, rem)
                        sub_size = q + (1 if rank < rem else 0)
                        sub_end = sub_offset + sub_size

                        # --- Fase 1: Cómputo paralelo (Forward + Loss + Backward) ---
                        tc0 = time.perf_counter()
                        if shuffle:
                            batch_idx = perm[sub_offset:sub_end]
                            X_sub = X_train[batch_idx]
                            y_sub = y_train[batch_idx]
                        else:
                            X_sub = X_train[sub_offset:sub_end]
                            y_sub = y_train[sub_offset:sub_end]

                        loss_sum_part = forward_backward_shard(
                            X_sub,
                            y_sub,
                            W_views,
                            b_views,
                            dW_views_r,
                            db_views_r,
                            actual_b,
                        )
                        ep_loss_sum_local += loss_sum_part
                        tc1 = time.perf_counter()
                        t_comp_total += tc1 - tc0

                        # --- Fase 2: Sincronización + All-Reduce por bloques + SGD ---
                        ts0 = tc1
                        barrier.wait()

                        if slice_len > 0:
                            np.copyto(acc_buf, grads_2d[0, p_start:p_end])
                            for k in range(1, num_workers):
                                acc_buf += grads_2d[k, p_start:p_end]

                            if momentum > 0.0:
                                vel_slice *= momentum
                                vel_slice += acc_buf
                                params_slice -= lr * vel_slice
                            else:
                                params_slice -= lr * acc_buf

                        barrier.wait()
                        t_sync_total += time.perf_counter() - ts0

                    # Promedio exacto de pérdida por muestra al cierre de la época (idéntico a V1)
                    ts_ep = time.perf_counter()
                    worker_losses[rank] = ep_loss_sum_local
                    barrier.wait()
                    if rank == 0:
                        epoch_losses[run_idx, ep] = float(np.sum(worker_losses)) / float(n_samples)
                    barrier.wait()
                    t_sync_total += time.perf_counter() - ts_ep

                t_wall = time.perf_counter() - t_wall_0
                t_cpu = time.process_time() - t_cpu_0

                stats[run_idx, rank, 0] = t_wall
                stats[run_idx, rank, 1] = t_comp_total
                stats[run_idx, rank, 2] = t_sync_total
                stats[run_idx, rank, 3] = t_cpu

                # Evaluar test_acc y test_loss de cada repetición fuera del reloj de entrenamiento
                if rank == 0 and "X_test" in cfg and cfg["X_test"] is not None:
                    acc, t_loss = evaluate_model(cfg["X_test"], cfg["y_test"], W_views, b_views)
                    eval_metrics[run_idx, 0] = acc
                    eval_metrics[run_idx, 1] = t_loss

                barrier.wait()

    except Exception:
        try:
            barrier.abort()
        except Exception:
            pass
        raise
    finally:
        for s in opened_shms:
            s.close()


def train_v2_shared_memory(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    layer_sizes: list[int],
    num_workers: int = 4,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.01,
    momentum: float = 0.0,
    init_mode: str = "normal001",
    seed: int = 42,
    seeds: list[int] | tuple[int, ...] | None = None,
    shuffle: bool = False,
    reps: int = 1,
    warmup: bool = False,
) -> dict:
    """
    Ejecuta el entrenamiento paralelo V2 en memoria compartida con `num_workers` procesos.
    Si se proporciona `seeds` (ej. (42, 43, 44, 45, 46) como en V1), ejecuta una repetición
    por cada semilla de la lista; de lo contrario repite `reps` veces con `seed`.
    """
    if num_workers < 1:
        raise ValueError("num_workers debe ser >= 1")

    timed_seeds = list(seeds) if seeds is not None else [seed] * reps
    run_seeds = ([0] + timed_seeds) if warmup else list(timed_seeds)
    total_runs = len(run_seeds)

    dtype = X_train.dtype
    n_samples, n_features = X_train.shape
    layout, total_params = build_param_layout(layer_sizes)
    elems_per_line = max(1, 64 // dtype.itemsize)
    padded_params = ((total_params + elems_per_line - 1) // elems_per_line) * elems_per_line

    shms: dict[str, SharedMemory] = {}

    def alloc_shm(key: str, nbytes: int) -> SharedMemory:
        s = SharedMemory(create=True, size=max(64, nbytes))
        shms[key] = s
        return s

    try:
        alloc_shm("X", X_train.nbytes)
        alloc_shm("y", y_train.nbytes)
        alloc_shm("params", total_params * dtype.itemsize)
        alloc_shm("vel", total_params * dtype.itemsize)
        alloc_shm("grads", num_workers * padded_params * dtype.itemsize)
        alloc_shm("perm", n_samples * np.dtype(np.int64).itemsize)
        alloc_shm("losses", num_workers * np.dtype(np.float64).itemsize)
        alloc_shm("epoch_losses", total_runs * epochs * np.dtype(np.float64).itemsize)
        alloc_shm("stats", total_runs * num_workers * 4 * np.dtype(np.float64).itemsize)
        alloc_shm("eval_metrics", total_runs * 2 * np.dtype(np.float64).itemsize)

        np.ndarray(X_train.shape, dtype=dtype, buffer=shms["X"].buf)[:] = X_train
        np.ndarray(y_train.shape, dtype=np.int64, buffer=shms["y"].buf)[:] = y_train

        shm_names = {k: v.name for k, v in shms.items()}

        cfg_child = {
            "dtype": dtype.name,
            "n_samples": n_samples,
            "n_features": n_features,
            "layer_sizes": layer_sizes,
            "padded_params": padded_params,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "momentum": momentum,
            "init_mode": init_mode,
            "shuffle": shuffle,
        }

        barrier = mp.Barrier(num_workers)
        children: list[mp.Process] = []
        for r in range(1, num_workers):
            p = mp.Process(
                target=_worker_spmd,
                args=(r, num_workers, run_seeds, cfg_child, shm_names, barrier),
            )
            p.start()
            children.append(p)

        cfg_rank0 = dict(cfg_child)
        cfg_rank0["local_shms"] = shms
        cfg_rank0["X_test"] = X_test
        cfg_rank0["y_test"] = y_test
        _worker_spmd(0, num_workers, run_seeds, cfg_rank0, shm_names, barrier)

        for p in children:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"El proceso trabajador terminó con código {p.exitcode}")

        final_params = np.ndarray((total_params,), dtype=dtype, buffer=shms["params"].buf).copy()
        all_epoch_losses = np.ndarray(
            (total_runs, epochs), dtype=np.float64, buffer=shms["epoch_losses"].buf
        ).copy()
        all_stats = np.ndarray(
            (total_runs, num_workers, 4), dtype=np.float64, buffer=shms["stats"].buf
        ).copy()
        all_eval = np.ndarray(
            (total_runs, 2), dtype=np.float64, buffer=shms["eval_metrics"].buf
        ).copy()

        start_idx = 1 if warmup else 0
        timed_stats = all_stats[start_idx:]
        timed_losses = all_epoch_losses[start_idx:]
        timed_eval = all_eval[start_idx:]

        total_flops = flops_per_epoch(n_samples, layer_sizes) * epochs
        runs_summary = []
        for r_idx, r_seed in enumerate(timed_seeds):
            t_wall = float(np.max(timed_stats[r_idx, :, 0]))
            t_comp = float(np.mean(timed_stats[r_idx, :, 1]))
            t_sync = float(np.mean(timed_stats[r_idx, :, 2]))
            cpu_sum = float(np.sum(timed_stats[r_idx, :, 3]))
            runs_summary.append(
                {
                    "rep": r_idx + 1,
                    "seed": int(r_seed),
                    "seconds": t_wall,
                    "compute_s": t_comp,
                    "sync_s": t_sync,
                    "throughput_img_s": (n_samples * epochs) / t_wall,
                    "gflops": (total_flops / t_wall) / 1e9,
                    "cpu_over_wall": cpu_sum / t_wall,
                    "final_loss": float(timed_losses[r_idx, -1]),
                    "test_accuracy": float(timed_eval[r_idx, 0]),
                    "test_loss": float(timed_eval[r_idx, 1]),
                }
            )

        return {
            "params": final_params,
            "epoch_losses": timed_losses[-1],
            "all_epoch_losses": timed_losses,
            "test_accuracy": float(timed_eval[-1, 0]),
            "test_loss": float(timed_eval[-1, 1]),
            "runs": runs_summary,
        }

    finally:
        for s in shms.values():
            try:
                s.close()
            except Exception:
                pass
            try:
                s.unlink()
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="V2: Entrenamiento paralelo de MLP (Fashion-MNIST) en memoria compartida."
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="v1_base",
        help="Configuración base predefinida (default: v1_base = idéntico a mlp_v1_secuencial.py).",
    )
    parser.add_argument("--workers", "-p", type=int, default=4, help="Número de procesos paralelos (p).")
    parser.add_argument("--layers", type=str, default=None, help="Capas separadas por coma, ej. 784,128,10.")
    parser.add_argument("--epochs", type=int, default=None, help="Número de épocas.")
    parser.add_argument("--batch-size", type=int, default=None, help="Tamaño global del mini-batch.")
    parser.add_argument("--lr", type=float, default=None, help="Tasa de aprendizaje (learning rate).")
    parser.add_argument("--momentum", type=float, default=None, help="Momento para SGD (0.0 = sin momento).")
    parser.add_argument("--init", choices=["he", "normal001"], default=None, help="Inicialización de pesos.")
    parser.add_argument("--dtype", choices=["float32", "float64"], default=None, help="Precisión numérica.")
    parser.add_argument("--n-samples", type=int, default=60000, help="Muestras de entrenamiento (max 60000).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla única si no se especifica --seeds.")
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Lista de semillas separadas por coma (ej. 42,43,44,45,46 como en V1).",
    )
    parser.add_argument("--shuffle", action="store_true", help="Barajar muestras en cada época.")
    parser.add_argument("--reps", type=int, default=1, help="Número de repeticiones (ignorado si se usa --seeds).")
    parser.add_argument("--warmup", action="store_true", help="Ejecutar 1 corrida previa de calentamiento.")
    parser.add_argument("--variant", type=str, default="v2_shm", help="Etiqueta para salida CSV.")
    parser.add_argument("--csv", action="store_true", help="Imprimir únicamente filas CSV.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    preset = PRESETS[args.preset]

    layers_str = args.layers if args.layers is not None else preset["layers"]
    layer_sizes = parse_layers(layers_str)
    epochs = args.epochs if args.epochs is not None else preset["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else preset["batch_size"]
    lr = args.lr if args.lr is not None else preset["lr"]
    momentum = args.momentum if args.momentum is not None else preset["momentum"]
    init_mode = args.init if args.init is not None else preset["init"]
    dtype_name = args.dtype if args.dtype is not None else preset["dtype"]
    dtype = np.float32 if dtype_name == "float32" else np.float64

    seeds_list = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds is not None
        else None
    )

    (X_train, y_train), (X_test, y_test) = load_fashion_mnist(
        dtype=dtype, n_train=args.n_samples
    )

    result = train_v2_shared_memory(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        layer_sizes=layer_sizes,
        num_workers=args.workers,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        momentum=momentum,
        init_mode=init_mode,
        seed=args.seed,
        seeds=seeds_list,
        shuffle=args.shuffle,
        reps=args.reps,
        warmup=args.warmup,
    )

    arch_tag = "-".join(str(d) for d in layer_sizes)

    if args.csv:
        for r in result["runs"]:
            print(
                f"{args.variant},{args.preset},{arch_tag},{len(X_train)},{batch_size},"
                f"{epochs},{args.workers},{r['rep']},{r['seed']},{r['seconds']:.6f},"
                f"{r['compute_s']:.6f},{r['sync_s']:.6f},{r['throughput_img_s']:.2f},"
                f"{r['gflops']:.3f},{r['cpu_over_wall']:.2f},"
                f"{r['final_loss']:.6f},{r['test_accuracy']:.2f},{r['test_loss']:.6f}"
            )
        return

    print(f"=== V2 Memoria Compartida (MLP {arch_tag}) ===")
    print(
        f"Procesos (p): {args.workers} | Muestras: {len(X_train)} | Batch: {batch_size} | "
        f"Épocas: {epochs} | Dtype: {dtype_name} | LR: {lr} | Momento: {momentum}"
    )
    for r in result["runs"]:
        print(
            f"  Rep {r['rep']} (semilla {r['seed']}) | Tiempo: {r['seconds']:.4f} s | "
            f"Loss: {r['final_loss']:.6f} | Test Loss: {r['test_loss']:.6f} | "
            f"Acc Test: {r['test_accuracy']:.2f}%"
        )

    times = [r["seconds"] for r in result["runs"]]
    comps = [r["compute_s"] for r in result["runs"]]
    syncs = [r["sync_s"] for r in result["runs"]]
    cpus = [r["cpu_over_wall"] for r in result["runs"]]
    gflops = [r["gflops"] for r in result["runs"]]
    thr = [r["throughput_img_s"] for r in result["runs"]]
    accs = [r["test_accuracy"] for r in result["runs"]]

    t_mean = float(np.mean(times))
    t_std = float(np.std(times, ddof=1)) if len(times) > 1 else 0.0
    print("\n--- Resumen de Rendimiento ---")
    if len(times) > 1:
        print(f"Tiempo total ({len(times)} reps): {t_mean:.4f} ± {t_std:.4f} s")
    else:
        print(f"Tiempo total       : {t_mean:.4f} s")
    print(
        f"Desglose promedio  : Cómputo = {np.mean(comps):.4f} s ({100*np.mean(comps)/t_mean:.1f}%) | "
        f"Sync/All-Reduce = {np.mean(syncs):.4f} s ({100*np.mean(syncs)/t_mean:.1f}%)"
    )
    print(f"Throughput         : {np.mean(thr):,.1f} imágenes/s | {np.mean(gflops):.2f} GFLOPS")
    print(f"CPU / Wall         : {np.mean(cpus):.2f} hilos efectivos")
    print(f"Accuracy Test media: {np.mean(accs):.2f}%")


if __name__ == "__main__":
    main()
