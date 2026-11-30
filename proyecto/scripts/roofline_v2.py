"""
Modelo Roofline Empírico + Teórico para V2 (Puntos extra de la Convocatoria).

1. Mide empíricamente el ancho de banda sostenible de memoria RAM (STREAM Triad)
   en 1 núcleo y en 6 núcleos físicos usando SharedMemory sobre arreglos de 64 MB
   (> 3.5x la caché L3 de 18 MiB del Intel Core i5-12400F).
2. Calcula los techos de cómputo pico en precisión simple (float32, AVX2 + 2xFMA =
   32 FLOP/ciclo/núcleo) para 1 núcleo y 6 núcleos físicos.
3. Calcula la Intensidad Aritmética (FLOP/Byte) y los GFLOPS reales alcanzados
   a partir de `results/resumen_v2.csv` tanto para:
     - Fase de Cómputo (Forward + Backward)
     - Fase de All-Reduce + SGD con Momento
     - Entrenamiento completo End-to-End (p=1 vs p=6)
4. Genera `results/roofline_datos.csv` y la gráfica `results/v2_roofline.png`.

Ejecutar desde la carpeta proyecto/:
  python3 scripts/roofline_v2.py
"""

from __future__ import annotations
import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import inspect
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_SHM_SUPPORTS_TRACK = "track" in inspect.signature(SharedMemory.__init__).parameters


def _open_shm(name: str) -> SharedMemory:
    if _SHM_SUPPORTS_TRACK:
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    try:
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        pass
    return shm


def _stream_worker(rank: int, num_workers: int, n_elems: int, reps: int, shm_names: dict, barrier) -> None:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"

    opened = []
    try:
        def get_s(k):
            s = _open_shm(shm_names[k])
            opened.append(s)
            return s

        sa, sb, sc, st = get_s("a"), get_s("b"), get_s("c"), get_s("times")
        a = np.ndarray((n_elems,), dtype=np.float32, buffer=sa.buf)
        b = np.ndarray((n_elems,), dtype=np.float32, buffer=sb.buf)
        c = np.ndarray((n_elems,), dtype=np.float32, buffer=sc.buf)
        times = np.ndarray((reps,), dtype=np.float64, buffer=st.buf)

        q, rem = divmod(n_elems, num_workers)
        s_idx = rank * q + min(rank, rem)
        e_idx = s_idx + q + (1 if rank < rem else 0)

        a_sub = a[s_idx:e_idx]
        b_sub = b[s_idx:e_idx]
        c_sub = c[s_idx:e_idx]
        scalar = np.float32(3.0)
        tmp = np.empty_like(a_sub)

        # Calentamiento
        np.multiply(c_sub, scalar, out=tmp)
        np.add(b_sub, tmp, out=a_sub)
        barrier.wait()

        for r in range(reps):
            barrier.wait()
            t0 = time.perf_counter()
            # Kernel tipo STREAM Triad: a[i] = b[i] + scalar * c[i]
            # Con tmp en caché o en lugar: np.multiply(c_sub, scalar, out=a_sub); a_sub += b_sub
            # Lecturas: c_sub (4B) + b_sub (4B) + escritura a_sub (4B) = 12 Bytes/elem (sin write-allocate: 16B con RFO)
            np.multiply(c_sub, scalar, out=a_sub)
            a_sub += b_sub
            barrier.wait()
            if rank == 0:
                times[r] = time.perf_counter() - t0
    finally:
        for s in opened:
            s.close()


def measure_dram_bandwidth_gbs(num_workers: int, n_elems: int = 16_000_000, reps: int = 5) -> float:
    """
    Mide ancho de banda STREAM Triad (a = b + s * c) sobre 3 arreglos de 64 MB c/u (192 MB > 18 MiB L3).
    Convención estándar STREAM: 3 * sizeof(float32) = 12 bytes útiles por elemento.
    """
    nbytes = n_elems * 4
    shms = {
        "a": SharedMemory(create=True, size=nbytes),
        "b": SharedMemory(create=True, size=nbytes),
        "c": SharedMemory(create=True, size=nbytes),
        "times": SharedMemory(create=True, size=reps * 8),
    }
    try:
        np.ndarray((n_elems,), dtype=np.float32, buffer=shms["b"].buf).fill(1.5)
        np.ndarray((n_elems,), dtype=np.float32, buffer=shms["c"].buf).fill(2.0)
        names = {k: v.name for k, v in shms.items()}
        barrier = mp.Barrier(num_workers)
        procs = [
            mp.Process(target=_stream_worker, args=(r, num_workers, n_elems, reps, names, barrier))
            for r in range(1, num_workers)
        ]
        for p in procs:
            p.start()
        _stream_worker(0, num_workers, n_elems, reps, names, barrier)
        for p in procs:
            p.join()

        times = np.ndarray((reps,), dtype=np.float64, buffer=shms["times"].buf).copy()
        bytes_transferred = 3.0 * nbytes  # convención STREAM: 2 lecturas + 1 escritura
        gbs_runs = (bytes_transferred / times) / 1e9
        return float(np.mean(gbs_runs))
    finally:
        for s in shms.values():
            s.close()
            s.unlink()


def compute_mlp_flops_and_bytes(
    layer_sizes: list[int], batch_size: int, num_workers: int
) -> dict[str, float]:
    """
    Calcula FLOPs y tráfico de memoria por paso de mini-batch para:
      - Fase de cómputo (Forward + Backward sobre sub-lote B_p = B / p)
      - Fase de All-Reduce + SGD con momento
    """
    bp = batch_size / float(num_workers)
    num_layers = len(layer_sizes) - 1

    flops_comp_total = 0.0
    bytes_comp_per_worker = 4.0 * (bp * layer_sizes[0])  # lectura de X_sub
    total_params = 0

    for l_idx in range(num_layers):
        din, dout = layer_sizes[l_idx], layer_sizes[l_idx + 1]
        total_params += din * dout + dout

        # FLOPs globales del lote completo B: Forward (2*B*din*dout) + dW (2*B*din*dout) + dA si l>0
        flops_comp_total += 4.0 * batch_size * din * dout
        if l_idx > 0:
            flops_comp_total += 2.0 * batch_size * din * dout

        # Bytes por trabajador (float32 = 4B): leer W en fwd/bwd + escribir dW + activaciones A y dZ
        w_bytes = 4.0 * (2.0 * din * dout)
        act_bytes = 4.0 * (3.0 * bp * dout)
        bytes_comp_per_worker += w_bytes + act_bytes

    bytes_comp_total = num_workers * bytes_comp_per_worker
    ai_comp = flops_comp_total / bytes_comp_total

    # Fase All-Reduce + Momento: (p-1) sumas + 3 ops momento = (p+2)*P FLOPs
    # Tráfico: leer p filas de grads + leer/escribir params y vel = (p+4)*P*4 bytes
    flops_sync_total = float(num_workers + 2) * total_params
    bytes_sync_total = 4.0 * float(num_workers + 4) * total_params
    ai_sync = flops_sync_total / bytes_sync_total

    ai_end_to_end = (flops_comp_total + flops_sync_total) / (bytes_comp_total + bytes_sync_total)

    return {
        "total_params": total_params,
        "flops_comp_step": flops_comp_total,
        "flops_sync_step": flops_sync_total,
        "ai_comp": ai_comp,
        "ai_sync": ai_sync,
        "ai_total": ai_end_to_end,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    res_csv = base_dir / "results" / "resumen_v2.csv"
    if not res_csv.exists():
        raise FileNotFoundError(f"Ejecuta primero run_v2.sh y plot_v2.py para generar {res_csv}")

    print("Midiendo ancho de banda sostenible de DRAM (STREAM Triad 192 MB)...")
    bw_1core = measure_dram_bandwidth_gbs(1)
    bw_6cores = measure_dram_bandwidth_gbs(6)
    print(f"  Ancho de banda DRAM (1 núcleo) : {bw_1core:.2f} GB/s")
    print(f"  Ancho de banda DRAM (6 núcleos): {bw_6cores:.2f} GB/s")

    # Picos teóricos de cómputo float32 en Intel Core i5-12400F (AVX2 + 2xFMA = 32 FLOP/ciclo/núcleo)
    # 1 núcleo turbo máx = 4.40 GHz -> 140.8 GFLOPS | 6 núcleos turbo all-core = 4.00 GHz -> 768.0 GFLOPS
    peak_1core = 1 * 4.40 * 32.0
    peak_6cores = 6 * 4.00 * 32.0

    res = pd.read_csv(res_csv)
    roof_rows = []

    for _, row in res[res["workers"].isin([1, 6])].iterrows():
        preset = row["preset"]
        p = int(row["workers"])
        layers = [int(x) for x in str(row["arch"]).split("-")]
        batch_size = int(row["batch_size"])
        n_samples = int(row["n_samples"])
        epochs = int(row["epochs"])
        n_steps = int(np.ceil(n_samples / batch_size)) * epochs

        metrics = compute_mlp_flops_and_bytes(layers, batch_size, p)
        gflops_total = float(row["gflops"])
        gflops_comp = (metrics["flops_comp_step"] * n_steps / float(row["comp_mean"])) / 1e9
        gflops_sync = (metrics["flops_sync_step"] * n_steps / float(row["sync_mean"])) / 1e9

        roof_rows.append(
            {
                "preset": preset,
                "arch": row["arch"],
                "workers": p,
                "ai_total": metrics["ai_total"],
                "gflops_total": gflops_total,
                "ai_comp": metrics["ai_comp"],
                "gflops_comp": gflops_comp,
                "ai_sync": metrics["ai_sync"],
                "gflops_sync": gflops_sync,
                "bw_dram_gbs": bw_1core if p == 1 else bw_6cores,
                "peak_gflops": peak_1core if p == 1 else peak_6cores,
            }
        )

    df_roof = pd.DataFrame(roof_rows)
    out_csv = base_dir / "results" / "roofline_datos.csv"
    df_roof.to_csv(out_csv, index=False)

    print("\n=== DATOS DEL MODELO ROOFLINE ===")
    print(df_roof.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # --- Graficar Modelo Roofline en escala log-log ---
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ai_x = np.logspace(-1, 2.5, 400)

    roof_1 = np.minimum(peak_1core, bw_1core * ai_x)
    roof_6 = np.minimum(peak_6cores, bw_6cores * ai_x)

    ax.loglog(
        ai_x,
        roof_6,
        "-",
        linewidth=2.2,
        color="#1f4e79",
        label=f"Techo 6 núcleos i5-12400F (Π={peak_6cores:.0f} GFLOPS, β={bw_6cores:.1f} GB/s)",
    )
    ax.loglog(
        ai_x,
        roof_1,
        "--",
        linewidth=1.8,
        color="#5b9bd5",
        label=f"Techo 1 núcleo i5-12400F (Π={peak_1core:.1f} GFLOPS, β={bw_1core:.1f} GB/s)",
    )

    # Puntos de cresta (Ridge points)
    ridge_6 = peak_6cores / bw_6cores
    ridge_1 = peak_1core / bw_1core
    ax.axvline(ridge_6, linestyle=":", color="#1f4e79", alpha=0.5)
    ax.text(ridge_6 * 1.06, peak_6cores * 0.68, f"Cresta 6c\nI*={ridge_6:.1f}", fontsize=8, color="#1f4e79")

    colors = {"chico": "#2ecc71", "mediano": "#e67e22", "propuesta": "#c0392b"}

    for preset, sub in df_roof.groupby("preset", sort=False):
        c = colors.get(preset, "black")
        r1 = sub[sub["workers"] == 1].iloc[0]
        r6 = sub[sub["workers"] == 6].iloc[0]

        # Entrenamiento completo p=1 vs p=6 conectado con flecha
        ax.scatter(r1["ai_total"], r1["gflops_total"], marker="o", s=75, color=c, zorder=5,
                   label=f"{preset} End-to-End (p=1 -> p=6)")
        ax.scatter(r6["ai_total"], r6["gflops_total"], marker="D", s=80, color=c, zorder=5)
        ax.annotate(
            "",
            xy=(r6["ai_total"], r6["gflops_total"]),
            xytext=(r1["ai_total"], r1["gflops_total"]),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.5),
        )
        # Posiciones de etiquetas ajustadas por tamaño para evitar traslapes visuales
        offsets_p1 = {"chico": (0.58, 0.80), "mediano": (0.85, 0.72), "propuesta": (1.10, 1.05)}
        offsets_p6 = {"chico": (0.62, 1.16), "mediano": (0.48, 0.78), "propuesta": (1.06, 1.14)}
        ox1, oy1 = offsets_p1.get(preset, (1.08, 0.88))
        ox6, oy6 = offsets_p6.get(preset, (0.65, 1.12))
        ax.text(r1["ai_total"] * ox1, r1["gflops_total"] * oy1, f"{preset} (p=1)", fontsize=8.2, color=c)
        ax.text(r6["ai_total"] * ox6, r6["gflops_total"] * oy6, f"{preset} (p=6)", fontsize=8.2, fontweight="bold", color=c)

        # Kernel de All-Reduce + SGD en p=6 (zona Memory-Bound)
        if preset == "propuesta":
            ax.scatter(
                r6["ai_sync"],
                r6["gflops_sync"],
                marker="X",
                s=95,
                color="#8e44ad",
                zorder=6,
                label="Fase All-Reduce + Momento (p=6, Memory-Bound)",
            )
            ax.text(
                r6["ai_sync"] * 1.15,
                r6["gflops_sync"] * 0.85,
                f"All-Reduce p=6\n(I={r6['ai_sync']:.2f} FLOP/B)",
                fontsize=8,
                color="#8e44ad",
            )

    ax.set_xlabel("Intensidad Aritmética I [FLOP / Byte]", fontsize=10.5)
    ax.set_ylabel("Rendimiento Alcanzado [GFLOPS (float32)]", fontsize=10.5)
    ax.set_title("Modelo Roofline — Entrenamiento Paralelo MLP (Intel Core i5-12400F)", fontsize=11.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.set_xlim(0.1, 300)
    ax.set_ylim(0.5, 1200)
    ax.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    fig_path = base_dir / "results" / "v2_roofline.png"
    fig.savefig(fig_path, dpi=160)
    print(f"\nArchivos Roofline guardados:\n  - {out_csv}\n  - {fig_path}")


if __name__ == "__main__":
    main()
