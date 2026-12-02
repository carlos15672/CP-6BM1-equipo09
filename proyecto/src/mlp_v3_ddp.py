"""
V3 — Entrenamiento del MLP con PyTorch DistributedDataParallel (DDP).

Usa la misma red, los mismos datos, el mismo orden de lotes y las mismas semillas
que V1 (mlp_v1_secuencial.py); lo que cambia es quién hace el cómputo:
  - CPU: p procesos con backend gloo, 1 hilo cada uno (igual que V2).
  - GPU: un proceso por GPU con backend nccl (Kaggle, 2 x Tesla T4).

Diseño (método de Foster):
  Particionamiento: cada mini-lote de B imágenes se reparte en p sub-lotes
    contiguos, con el mismo reparto que V2.
  Comunicación: DDP junta los gradientes de los p procesos con all-reduce.
    Registramos un hook que SUMA en lugar de promediar (lo que hace DDP por
    defecto), porque cada proceso ya divide su pérdida entre el B global.
  Aglomeración: cada proceso copia una sola vez todos sus sub-lotes a un bloque
    contiguo (en la GPU si se usa cuda) y DDP agrupa los gradientes en
    "buckets" para mandar pocos mensajes grandes en vez de uno por tensor.
  Mapeo: un proceso por núcleo (cpu) o uno por GPU (cuda).

Uso (desde proyecto/src):
  python mlp_v3_ddp.py --preset v1_base -p 4                     # CPU, gloo
  python mlp_v3_ddp.py --preset v1_base --device cuda -p 2       # GPUs, nccl
  python mlp_v3_ddp.py --preset v1_2048 -p 4 --seeds 42,43,44,45,46 --warmup
"""

from __future__ import annotations
import os

# Igual que V1 y V2: un hilo de BLAS/OpenMP por proceso. Va antes de importar
# NumPy y PyTorch para que no abran hilos extra.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"
# PyTorch para Windows no trae libuv; sin esto falla el TCPStore de gloo.
os.environ.setdefault("USE_LIBUV", "0")

import argparse
from contextlib import nullcontext
import socket
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from dataset import load_fashion_mnist
from mlp_core import build_param_layout, flops_per_epoch, init_parameters, parse_layers, unpack_views
from mlp_v2_shm import PRESETS

DEFAULT_SEEDS = (42, 43, 44, 45, 46)


class MLP(torch.nn.Module):
    """Misma red que V1: W con forma (entrada, salida), b con forma (1, salida) y ReLU."""

    def __init__(self, layer_sizes: list[int], dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.layout, _ = build_param_layout(layer_sizes)
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.W.append(torch.nn.Parameter(torch.zeros(fan_in, fan_out, dtype=dtype, device=device)))
            self.b.append(torch.nn.Parameter(torch.zeros(1, fan_out, dtype=dtype, device=device)))

    def cargar_vector(self, flat: np.ndarray) -> None:
        """Copia los pesos desde el vector plano de mlp_core.init_parameters (W1, b1, W2, b2...)."""
        W_np, b_np = unpack_views(flat, self.layout)
        with torch.no_grad():
            for W, b, Wn, bn in zip(self.W, self.b, W_np, b_np):
                W.copy_(torch.from_numpy(Wn))
                b.copy_(torch.from_numpy(bn))

    def a_vector(self) -> np.ndarray:
        """Pesos en un vector plano con el mismo orden que V1 y V2 (para compararlos)."""
        partes = []
        for W, b in zip(self.W, self.b):
            partes += [W.detach().reshape(-1), b.detach().reshape(-1)]
        return torch.cat(partes).to("cpu", torch.float64).numpy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = torch.relu(x @ W + b)
        return x @ self.W[-1] + self.b[-1]


def suma_perdidas(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Suma de la entropía cruzada del sub-lote con la misma fórmula de V1:
    log(sum(exp(z - max))) - (z_y - max). El máximo se trata como constante
    (detach), igual que en V1, así el gradiente queda softmax - one_hot.
    """
    z = z - z.max(dim=1, keepdim=True).values.detach()
    return (torch.log(torch.exp(z).sum(dim=1)) - z.gather(1, y[:, None]).squeeze(1)).sum()


def allreduce_suma(grupo, bucket):
    """Hook de DDP: suma (sin promediar) el bucket de gradientes de todos los procesos."""
    fut = dist.all_reduce(bucket.buffer(), group=grupo, async_op=True).get_future()
    return fut.then(lambda f: f.value()[0])


def sublotes_del_proceso(n: int, batch_size: int, rank: int, ws: int) -> list[tuple[int, int, int]]:
    """
    Igual que V2: el lote [b0, b0 + B) se parte en ws bloques contiguos y los
    primeros B mod ws procesos reciben una imagen más.
    Regresa (inicio_global, tamaño, B_del_lote) para cada lote de la época.
    """
    trozos = []
    for b0 in range(0, n, batch_size):
        B = min(batch_size, n - b0)
        q, rem = divmod(B, ws)
        inicio = b0 + rank * q + min(rank, rem)
        tam = q + (1 if rank < rem else 0)
        trozos.append((inicio, tam, B))
    return trozos


def _sincronizar(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _proceso(rank: int, ws: int, cfg: dict, rutas: dict, salida: str) -> None:
    """Código que ejecuta cada uno de los p procesos (patrón SPMD)."""
    if cfg["device"] == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        torch.backends.cuda.matmul.allow_tf32 = False  # misma precisión en cualquier GPU
    else:
        device = torch.device("cpu")
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    # device_id fija la GPU de cada proceso para NCCL (y quita el aviso de barrier()).
    extra = {"device_id": device} if device.type == "cuda" else {}
    dist.init_process_group(cfg["backend"], init_method=cfg["init_method"], rank=rank, world_size=ws, **extra)
    try:
        dtype = torch.float32 if cfg["dtype"] == "float32" else torch.float64
        epochs, batch_size = cfg["epochs"], cfg["batch_size"]

        # Cada proceso solo guarda sus sub-lotes, ya contiguos y en su dispositivo.
        X_all = np.load(rutas["X_train"], mmap_mode="r")
        y_all = np.load(rutas["y_train"], mmap_mode="r")
        n = len(y_all)
        trozos = sublotes_del_proceso(n, batch_size, rank, ws)
        X_local = torch.from_numpy(np.concatenate([X_all[i:i + t] for i, t, _ in trozos])).to(device, dtype)
        y_local = torch.from_numpy(np.concatenate([y_all[i:i + t] for i, t, _ in trozos])).to(device, torch.long)
        del X_all, y_all
        pasos, ini = [], 0
        for _, tam, B in trozos:
            pasos.append((ini, ini + tam, float(B)))
            ini += tam

        if rank == 0:
            X_test = torch.from_numpy(np.load(rutas["X_test"])).to(device, dtype)
            y_test = torch.from_numpy(np.load(rutas["y_test"])).to(device, torch.long)

        modelo = MLP(cfg["layer_sizes"], dtype, device)
        ddp = DDP(modelo, device_ids=[rank] if device.type == "cuda" else None)
        ddp.register_comm_hook(None, allreduce_suma)
        # Modo de control para medir comunicación: sin all-reduce cada proceso
        # actualiza con su gradiente parcial (el resultado NO es válido, solo el tiempo).
        sin_comm = cfg["sin_comunicacion"]

        resultados = []
        for semilla in cfg["run_seeds"]:
            modelo.cargar_vector(init_parameters(cfg["layer_sizes"], seed=semilla,
                                                 init_mode=cfg["init_mode"], dtype=np.float64))
            opt = torch.optim.SGD(modelo.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
            perdidas = []

            _sincronizar(device)
            dist.barrier()
            t0, c0 = time.perf_counter(), time.process_time()
            for _ in range(epochs):
                acumulada = torch.zeros((), dtype=torch.float64, device=device)
                for a, b, B in pasos:
                    with ddp.no_sync() if sin_comm else nullcontext():
                        suma = suma_perdidas(ddp(X_local[a:b]), y_local[a:b])
                        (suma / B).backward()
                    opt.step()
                    opt.zero_grad()
                    acumulada += suma.detach()
                dist.all_reduce(acumulada)
                perdidas.append(acumulada)
            _sincronizar(device)
            t_wall = time.perf_counter() - t0
            t_cpu = time.process_time() - c0

            # El tiempo de la corrida es el del proceso más lento; el CPU se suma.
            t_max = torch.tensor([t_wall], dtype=torch.float64, device=device)
            cpu_total = torch.tensor([t_cpu], dtype=torch.float64, device=device)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            dist.all_reduce(cpu_total)

            if rank == 0:
                with torch.no_grad():
                    z = modelo(X_test)
                    # Igual que V1: aciertos / n * 100 (la media de PyTorch en GPU redondea distinto)
                    aciertos = int((z.argmax(dim=1) == y_test).sum())
                    acc = aciertos / len(y_test) * 100.0
                    t_loss = float(suma_perdidas(z, y_test)) / len(y_test)
                resultados.append({
                    "seed": int(semilla),
                    "seconds": float(t_max[0]),
                    "cpu_s": float(cpu_total[0]),
                    "epoch_losses": [float(p) / n for p in perdidas],
                    "test_accuracy": acc,
                    "test_loss": t_loss,
                    "params": modelo.a_vector(),
                })
            dist.barrier()

        if rank == 0:
            torch.save(resultados, salida)
    finally:
        dist.destroy_process_group()


def _puerto_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def entrenar_v3(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    layer_sizes: list[int],
    workers: int = 1,
    device: str = "cpu",
    backend: str | None = None,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.01,
    momentum: float = 0.0,
    init_mode: str = "normal001",
    seeds: list[int] | tuple[int, ...] = (42,),
    warmup: bool = False,
    sin_comunicacion: bool = False,
) -> dict:
    """
    Lanza `workers` procesos DDP, entrena una vez por semilla y regresa las
    métricas con el mismo formato que train_v2_shared_memory. El dtype se toma de X_train.
    """
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Se pidió --device cuda pero PyTorch no ve ninguna GPU.")
        if workers > torch.cuda.device_count():
            raise RuntimeError(f"Hay {torch.cuda.device_count()} GPU(s); no se pueden usar {workers} procesos.")
    if backend is None:
        backend = "nccl" if device == "cuda" and dist.is_nccl_available() else "gloo"

    seeds = list(seeds)
    run_seeds = ([0] + seeds) if warmup else seeds
    cfg = {
        "device": device,
        "backend": backend,
        "init_method": f"tcp://127.0.0.1:{_puerto_libre()}",
        "dtype": X_train.dtype.name,
        "layer_sizes": list(layer_sizes),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "momentum": momentum,
        "init_mode": init_mode,
        "run_seeds": run_seeds,
        "sin_comunicacion": sin_comunicacion,
    }

    with tempfile.TemporaryDirectory(prefix="mlp_v3_") as tmp:
        rutas = {}
        for nombre, arr in (("X_train", X_train), ("y_train", y_train), ("X_test", X_test), ("y_test", y_test)):
            rutas[nombre] = str(Path(tmp) / f"{nombre}.npy")
            np.save(rutas[nombre], np.ascontiguousarray(arr))
        salida = str(Path(tmp) / "resultados.pt")
        mp.spawn(_proceso, args=(workers, cfg, rutas, salida), nprocs=workers, join=True)
        corridas = torch.load(salida, weights_only=False)

    if warmup:
        corridas = corridas[1:]
    n = len(X_train)
    total_flops = flops_per_epoch(n, list(layer_sizes)) * epochs
    runs = []
    for rep, r in enumerate(corridas, start=1):
        t = r["seconds"]
        runs.append({
            "rep": rep,
            "seed": r["seed"],
            "seconds": t,
            "throughput_img_s": n * epochs / t,
            "gflops": total_flops / t / 1e9,
            "cpu_over_wall": r["cpu_s"] / t,
            "final_loss": r["epoch_losses"][-1],
            "epoch_losses": r["epoch_losses"],
            "test_accuracy": r["test_accuracy"],
            "test_loss": r["test_loss"],
            "params": r["params"],
        })
    return {"runs": runs, "backend": backend, "device": device}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V3: MLP (Fashion-MNIST) con PyTorch DDP.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="v1_base",
                        help="Configuración base (default: v1_base = idéntica a mlp_v1_secuencial.py).")
    parser.add_argument("--workers", "-p", type=int, default=2, help="Número de procesos DDP.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--backend", choices=["gloo", "nccl"], default=None,
                        help="Por defecto: nccl con cuda (si existe) y gloo con cpu.")
    parser.add_argument("--layers", type=str, default=None, help="Capas separadas por coma, ej. 784,128,10.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--init", choices=["he", "normal001"], default=None)
    parser.add_argument("--dtype", choices=["float32", "float64"], default=None)
    parser.add_argument("--n-samples", type=int, default=60000)
    parser.add_argument("--seeds", type=str, default="42", help="Semillas separadas por coma, ej. 42,43,44,45,46.")
    parser.add_argument("--warmup", action="store_true", help="Corrida previa de calentamiento (semilla 0).")
    parser.add_argument("--sin-comunicacion", action="store_true",
                        help="Control de tiempo sin all-reduce (el modelo resultante NO es válido).")
    parser.add_argument("--csv", action="store_true", help="Imprimir solo filas CSV.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    preset = PRESETS[args.preset]

    def elegir(valor, clave):
        return valor if valor is not None else preset[clave]

    layer_sizes = parse_layers(elegir(args.layers, "layers"))
    epochs = elegir(args.epochs, "epochs")
    batch_size = elegir(args.batch_size, "batch_size")
    lr = elegir(args.lr, "lr")
    momentum = elegir(args.momentum, "momentum")
    init_mode = elegir(args.init, "init")
    dtype_name = elegir(args.dtype, "dtype")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    (X_train, y_train), (X_test, y_test) = load_fashion_mnist(
        dtype=np.float32 if dtype_name == "float32" else np.float64, n_train=args.n_samples)

    res = entrenar_v3(X_train, y_train, X_test, y_test, layer_sizes, workers=args.workers,
                      device=args.device, backend=args.backend, epochs=epochs, batch_size=batch_size,
                      lr=lr, momentum=momentum, init_mode=init_mode, seeds=seeds,
                      warmup=args.warmup, sin_comunicacion=args.sin_comunicacion)

    arch = "-".join(str(d) for d in layer_sizes)
    variante = f"v3_ddp_{args.device}" + ("_sincomm" if args.sin_comunicacion else "")
    if args.csv:
        for r in res["runs"]:
            print(f"{variante},{args.preset},{arch},{dtype_name},{len(X_train)},{batch_size},{epochs},"
                  f"{args.workers},{r['rep']},{r['seed']},{r['seconds']:.6f},{r['throughput_img_s']:.2f},"
                  f"{r['gflops']:.3f},{r['cpu_over_wall']:.2f},{r['final_loss']:.6f},"
                  f"{r['test_accuracy']:.2f},{r['test_loss']:.6f}")
        return

    print(f"=== V3 DDP (MLP {arch}) | {args.device} | backend {res['backend']} ===")
    print(f"Procesos (p): {args.workers} | Muestras: {len(X_train)} | Batch: {batch_size} | "
          f"Épocas: {epochs} | Dtype: {dtype_name} | LR: {lr} | Momento: {momentum}")
    if args.sin_comunicacion:
        print("AVISO: corrida sin all-reduce; solo sirve para medir tiempo, el modelo no es válido.")
    for r in res["runs"]:
        print(f"  Rep {r['rep']} (semilla {r['seed']}) | Tiempo: {r['seconds']:.4f} s | "
              f"Loss: {r['final_loss']:.6f} | Test Loss: {r['test_loss']:.6f} | "
              f"Acc Test: {r['test_accuracy']:.2f}%")
    t = np.array([r["seconds"] for r in res["runs"]])
    desv = f" ± {t.std(ddof=1):.4f}" if len(t) > 1 else ""
    print(f"\nTiempo ({len(t)} reps): {t.mean():.4f}{desv} s | "
          f"{np.mean([r['throughput_img_s'] for r in res['runs']]):,.0f} imágenes/s | "
          f"{np.mean([r['gflops'] for r in res['runs']]):.2f} GFLOPS | "
          f"CPU/Wall {np.mean([r['cpu_over_wall'] for r in res['runs']]):.2f}")


if __name__ == "__main__":
    main()
