"""
Genera tablas resumen y gráficas oficiales de la comparación V1 (Secuencial oficial)
frente a V2 (Memoria Compartida):
  1. resumen_v1_vs_v2.csv
  2. v1_vs_v2_speedup_eficiencia.png  (Tiempo, Speedup + Ley de Amdahl, Eficiencia)
  3. v1_vs_v2_leyes_y_desglose.png    (Karp-Flatt, Gustafson-Barsis, Desglose Cómputo vs Sync)
  4. v1_perfilado_oficial.png         (Las 8 etapas exactas del perfilado oficial de V1)
  5. v1_vs_v2_roofline.png            (Modelo Roofline FP64 con STREAM Triad real)

Ejecutar desde proyecto/:
  python3 scripts/plot_v1_vs_v2.py
"""

from __future__ import annotations
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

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


def _stream_worker_fp64(rank: int, num_workers: int, n_elems: int, reps: int, shm_names: dict, barrier) -> None:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"
    opened = []
    try:
        def get_s(k):
            s = _open_shm(shm_names[k])
            opened.append(s)
            return s

        sa, sb, sc, st = get_s("a"), get_s("b"), get_s("c"), get_s("times")
        a = np.ndarray((n_elems,), dtype=np.float64, buffer=sa.buf)
        b = np.ndarray((n_elems,), dtype=np.float64, buffer=sb.buf)
        c = np.ndarray((n_elems,), dtype=np.float64, buffer=sc.buf)
        times = np.ndarray((reps,), dtype=np.float64, buffer=st.buf)

        q, rem = divmod(n_elems, num_workers)
        s_idx = rank * q + min(rank, rem)
        e_idx = s_idx + q + (1 if rank < rem else 0)

        a_sub, b_sub, c_sub = a[s_idx:e_idx], b[s_idx:e_idx], c[s_idx:e_idx]
        scalar = np.float64(3.0)

        np.multiply(c_sub, scalar, out=a_sub)
        a_sub += b_sub
        barrier.wait()

        for r in range(reps):
            barrier.wait()
            t0 = time.perf_counter()
            np.multiply(c_sub, scalar, out=a_sub)
            a_sub += b_sub
            barrier.wait()
            if rank == 0:
                times[r] = time.perf_counter() - t0
    finally:
        for s in opened:
            s.close()


def measure_dram_bw_fp64(num_workers: int, n_elems: int = 8_000_000, reps: int = 5) -> float:
    """STREAM Triad FP64 sobre 3 arreglos de 64 MB c/u (192 MB > 18 MiB L3)."""
    nbytes = n_elems * 8
    shms = {
        "a": SharedMemory(create=True, size=nbytes),
        "b": SharedMemory(create=True, size=nbytes),
        "c": SharedMemory(create=True, size=nbytes),
        "times": SharedMemory(create=True, size=reps * 8),
    }
    try:
        np.ndarray((n_elems,), dtype=np.float64, buffer=shms["b"].buf).fill(1.5)
        np.ndarray((n_elems,), dtype=np.float64, buffer=shms["c"].buf).fill(2.0)
        names = {k: v.name for k, v in shms.items()}
        barrier = mp.Barrier(num_workers)
        procs = [
            mp.Process(target=_stream_worker_fp64, args=(r, num_workers, n_elems, reps, names, barrier))
            for r in range(1, num_workers)
        ]
        for p in procs:
            p.start()
        _stream_worker_fp64(0, num_workers, n_elems, reps, names, barrier)
        for p in procs:
            p.join()
        times = np.ndarray((reps,), dtype=np.float64, buffer=shms["times"].buf).copy()
        return float(np.mean((3.0 * nbytes / times) / 1e9))
    finally:
        for s in shms.values():
            s.close()
            s.unlink()


def fit_amdahl_f(p_vals: np.ndarray, s_vals: np.ndarray, max_phys: int = 6) -> float:
    mask = (p_vals > 1) & (p_vals <= max_phys)
    if not np.any(mask):
        mask = p_vals > 1
    p_sub = p_vals[mask].astype(float)
    s_sub = s_vals[mask].astype(float)
    e_vals = (1.0 / s_sub - 1.0 / p_sub) / (1.0 - 1.0 / p_sub)
    return float(np.clip(np.mean(e_vals), 1e-4, 0.999))


def compute_fp64_ai(layer_sizes: list[int], batch_size: int, num_workers: int) -> dict[str, float]:
    """Intensidad aritmética FP64 (8 bytes/elemento) para SGD sin momento (V1/V2)."""
    bp = batch_size / float(num_workers)
    bpe = 8.0  # float64 = 8 bytes
    flops_comp = 0.0
    bytes_comp_worker = bpe * (bp * layer_sizes[0])
    total_params = 0

    for l_idx in range(len(layer_sizes) - 1):
        din, dout = layer_sizes[l_idx], layer_sizes[l_idx + 1]
        total_params += din * dout + dout
        flops_comp += 4.0 * batch_size * din * dout
        if l_idx > 0:
            flops_comp += 2.0 * batch_size * din * dout
        bytes_comp_worker += bpe * (2.0 * din * dout) + bpe * (3.0 * bp * dout)

    bytes_comp_total = num_workers * bytes_comp_worker
    # All-Reduce + SGD sin momento: (p-1) sumas + 2 ops (lr*g, param-=) = (p+1)*P FLOPs
    # Tráfico: leer p gradientes + leer/escribir params = (p+2)*P*8 bytes
    flops_sync = float(num_workers + 1) * total_params
    bytes_sync = bpe * float(num_workers + 2) * total_params
    return {
        "flops_comp_step": flops_comp,
        "flops_sync_step": flops_sync,
        "ai_comp": flops_comp / bytes_comp_total,
        "ai_sync": flops_sync / bytes_sync,
        "ai_total": (flops_comp + flops_sync) / (bytes_comp_total + bytes_sync),
    }


def plot_v1_profile(results_dir: Path) -> None:
    prof_csv = results_dir / "v1_perfilado_oficial.csv"
    if not prof_csv.exists():
        return
    dfp = pd.read_csv(prof_csv).sort_values("promedio_pct", ascending=True)
    labels_map = {
        "seleccion_lote": "Selección de lote",
        "forward_oculta": "Forward oculta (X @ W1 + ReLU)",
        "forward_salida_softmax": "Forward salida + Softmax",
        "perdida": "Pérdida (LogSumExp)",
        "backward_salida": "Backward salida (dW2, db2)",
        "backward_oculta": "Backward oculta (dW1, db1)",
        "actualizacion": "Actualización SGD",
        "otros": "Otros (control / bucle)",
    }
    labels = [labels_map.get(e, e) for e in dfp["etapa"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = ["#95a5a6" if e in ("otros", "seleccion_lote", "perdida")
              else "#e74c3c" if e == "actualizacion"
              else "#2980b9" if "forward" in e else "#27ae60"
              for e in dfp["etapa"]]
    bars = ax.barh(labels, dfp["promedio_pct"], xerr=dfp["desviacion_pct"], capsize=3, color=colors)
    for bar, (_, row) in zip(bars, dfp.iterrows()):
        ax.text(
            bar.get_width() + row["desviacion_pct"] + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['promedio_pct']:.2f}% ({row['promedio_s']:.3f} s)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Porcentaje del tiempo total de entrenamiento (5 épocas, 5 semillas) [%]")
    ax.set_title("Perfilado Oficial de V1 Secuencial (784 → 128 → 10, batch=128, float64, 1 hilo)")
    ax.set_xlim(0, max(dfp["promedio_pct"]) * 1.32)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_png = results_dir / "v1_perfilado_oficial.png"
    fig.savefig(out_png, dpi=160)
    print(f"Gráfica de perfilado oficial V1 guardada en: {out_png}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    results_dir = base_dir / "results"
    csv_path = results_dir / "v1_vs_v2_tiempos.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Ejecuta primero src/benchmark_v1_vs_v2.py para generar {csv_path}")

    plot_v1_profile(results_dir)

    df = pd.read_csv(csv_path)
    preset_order = ["v1_base", "v1_512", "v1_2048"]
    preset_rank = {k: i for i, k in enumerate(preset_order)}

    group_cols = ["preset", "arch", "dtype", "n_samples", "batch_size", "epochs", "workers", "variant"]
    g = (
        df.groupby(group_cols, as_index=False)
        .agg(
            reps=("seconds", "count"),
            t_mean=("seconds", "mean"),
            t_std=("seconds", "std"),
            comp_mean=("compute_s", "mean"),
            sync_mean=("sync_s", "mean"),
            throughput=("throughput_img_s", "mean"),
            gflops=("gflops", "mean"),
            cpu_over_wall=("cpu_over_wall", "mean"),
            final_loss=("final_loss", "mean"),
            test_acc=("test_accuracy", "mean"),
            test_loss=("test_loss", "mean"),
        )
    )
    g["_ord"] = g["preset"].map(lambda x: preset_rank.get(x, 99))
    g = g.sort_values(["_ord", "workers"]).drop(columns=["_ord"])
    g["t_std"] = g["t_std"].fillna(0.0)
    g["rel_std_pct"] = (g["t_std"] / g["t_mean"]) * 100.0

    rows = []
    for preset, sub in g.groupby("preset", sort=False):
        base = sub[sub["variant"] == "v1_oficial"]
        if base.empty:
            base = sub[sub["workers"] == 1]
        t1 = float(base.iloc[0]["t_mean"])
        for _, row in sub.iterrows():
            p = int(row["workers"])
            tp = float(row["t_mean"])
            sp = t1 / tp
            ef = sp / p
            kf = (1.0 / sp - 1.0 / p) / (1.0 - 1.0 / p) if p > 1 else np.nan
            alpha_p = float(row["sync_mean"]) / tp
            gustafson = p - alpha_p * (p - 1)
            item = row.to_dict()
            item.update({
                "t1_v1": t1,
                "speedup": sp,
                "efficiency": ef,
                "karp_flatt_e": kf,
                "sync_pct": alpha_p * 100.0,
                "gustafson_speedup": gustafson,
            })
            rows.append(item)

    res = pd.DataFrame(rows)
    out_csv = results_dir / "resumen_v1_vs_v2.csv"
    res.to_csv(out_csv, index=False)

    cols_show = [
        "preset", "arch", "batch_size", "workers", "t_mean", "t_std",
        "speedup", "efficiency", "karp_flatt_e", "sync_pct", "gflops", "cpu_over_wall", "test_acc",
    ]
    print("\n=== TABLA RESUMEN OFICIAL V1 vs V2 (5 semillas: 42..46, float64) ===")
    print(res[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    pretty_names = {
        "v1_base": "v1_base (784-128-10, B=128)",
        "v1_512": "v1_512 (784-512-10, B=512)",
        "v1_2048": "v1_2048 (784-2048-10, B=512)",
    }

    # --- FIGURA 1: Tiempo, Speedup + Amdahl, Eficiencia ---
    fig1, ax1 = plt.subplots(1, 3, figsize=(15.5, 4.8))
    max_p = int(res["workers"].max())
    p_grid = np.linspace(1, max_p, 120)
    ax1[1].plot(p_grid, p_grid, "--", color="gray", alpha=0.65, label="Ideal S(p) = p")
    ax1[1].axhline(1.0, linestyle=":", color="black", alpha=0.45)
    ax1[2].axhline(1.0, linestyle="--", color="gray", alpha=0.65, label="Ideal E(p) = 1.0")

    for preset, sub in res.groupby("preset", sort=False):
        sub = sub.sort_values("workers")
        lbl = pretty_names.get(preset, preset)
        ax1[0].errorbar(sub["workers"], sub["t_mean"], yerr=sub["t_std"], marker="o", capsize=3, label=lbl)
        line = ax1[1].plot(sub["workers"], sub["speedup"], marker="o", label=lbl)[0]
        f_est = fit_amdahl_f(sub["workers"].to_numpy(), sub["speedup"].to_numpy())
        s_am = 1.0 / (f_est + (1.0 - f_est) / p_grid)
        ax1[1].plot(
            p_grid, s_am, ":", color=line.get_color(), alpha=0.85,
            label=f"Amdahl {preset} (f={f_est:.2f}, Smáx={1/f_est:.2f}x)",
        )
        ax1[2].plot(sub["workers"], sub["efficiency"], marker="o", label=lbl)

    for a in ax1:
        a.set_xticks(sorted(res["workers"].unique()))
        a.grid(True, linestyle=":", alpha=0.5)
    ax1[0].set(xlabel="Procesos / Hilos (p)", ylabel="Tiempo de pared [s]", title="Tiempo V1 (p=1) vs V2 (media ± DE)")
    ax1[1].set(xlabel="Procesos / Hilos (p)", ylabel="Speedup S(p) = T_V1 / T_V2(p)", title="Speedup vs Procesos (con Amdahl)", ylim=(0, max(5.5, res["speedup"].max() * 1.45)))
    ax1[2].set(xlabel="Procesos / Hilos (p)", ylabel="Eficiencia E(p) = S(p) / p", title="Eficiencia Paralela", ylim=(0, 1.15))
    for a in ax1:
        a.legend(fontsize=7.8)
    fig1.tight_layout()
    fig1.savefig(results_dir / "v1_vs_v2_speedup_eficiencia.png", dpi=160)

    # --- FIGURA 2: Karp-Flatt, Gustafson-Barsis, Desglose Cómputo vs Sync ---
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for preset, sub in res.groupby("preset", sort=False):
        lbl = pretty_names.get(preset, preset)
        sub_gt1 = sub[sub["workers"] > 1].sort_values("workers")
        ax2[0].plot(sub_gt1["workers"], sub_gt1["karp_flatt_e"], marker="s", label=lbl)
        sub_s = sub.sort_values("workers")
        ax2[1].plot(sub_s["workers"], sub_s["gustafson_speedup"], marker="^", label=f"Gustafson {preset}")

    ax2[1].plot(p_grid, p_grid, "--", color="gray", alpha=0.6, label="Lineal p")

    sub_big = res[res["preset"] == "v1_2048"].sort_values("workers")
    xpos = np.arange(len(sub_big))
    ax2[2].bar(xpos, sub_big["comp_mean"], width=0.55, label="Cómputo (Forward+Backward)")
    ax2[2].bar(xpos, sub_big["sync_mean"], width=0.55, bottom=sub_big["comp_mean"], label="Sincronización + All-Reduce")
    ax2[2].set_xticks(xpos)
    ax2[2].set_xticklabels([f"V1\n(p=1)" if w == 1 else f"V2\n(p={w})" for w in sub_big["workers"]])

    ax2[0].set(xlabel="Procesos (p)", ylabel="Fracción serial e(p)", title="Métrica de Karp-Flatt e(p)")
    ax2[0].set_xticks(sorted(res[res["workers"] > 1]["workers"].unique()))
    ax2[1].set(xlabel="Procesos (p)", ylabel="Speedup escalado S_G(p)", title="Ley de Gustafson-Barsis")
    ax2[1].set_xticks(sorted(res["workers"].unique()))
    ax2[2].set(xlabel="Versión / Procesos", ylabel="Tiempo promedio [s]", title="Desglose Cómputo vs Sync (v1_2048)")
    for a in ax2:
        a.grid(True, linestyle=":", alpha=0.5)
        a.legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig(results_dir / "v1_vs_v2_leyes_y_desglose.png", dpi=160)

    # --- FIGURA 3: Modelo Roofline FP64 ---
    print("\nMidiendo ancho de banda DRAM en FP64 (STREAM Triad 192 MB)...")
    bw_1 = measure_dram_bw_fp64(1)
    bw_6 = measure_dram_bw_fp64(6)
    print(f"  Ancho de banda DRAM FP64 (1 núcleo): {bw_1:.2f} GB/s | (6 núcleos): {bw_6:.2f} GB/s")

    # Intel Core i5-12400F AVX2 + 2xFMA en FP64: 4 doubles * 2 FMA * 2 puertos = 16 DP FLOP/ciclo/núcleo
    peak_1 = 1 * 4.40 * 16.0   # 70.4 GFLOPS FP64
    peak_6 = 6 * 4.00 * 16.0   # 384.0 GFLOPS FP64

    roof_rows = []
    for _, row in res[res["workers"].isin([1, 6])].iterrows():
        preset = row["preset"]
        p = int(row["workers"])
        layers = [int(x) for x in str(row["arch"]).split("-")]
        bs = int(row["batch_size"])
        n_steps = int(np.ceil(int(row["n_samples"]) / bs)) * int(row["epochs"])
        m = compute_fp64_ai(layers, bs, p)
        g_comp = (m["flops_comp_step"] * n_steps / float(row["comp_mean"])) / 1e9
        g_sync = (m["flops_sync_step"] * n_steps / float(row["sync_mean"])) / 1e9 if row["sync_mean"] > 0 else np.nan
        roof_rows.append({
            "preset": preset, "arch": row["arch"], "workers": p,
            "ai_total": m["ai_total"], "gflops_total": float(row["gflops"]),
            "ai_comp": m["ai_comp"], "gflops_comp": g_comp,
            "ai_sync": m["ai_sync"], "gflops_sync": g_sync,
            "bw_dram_gbs": bw_1 if p == 1 else bw_6,
            "peak_fp64_gflops": peak_1 if p == 1 else peak_6,
        })
    df_r = pd.DataFrame(roof_rows)
    df_r.to_csv(results_dir / "roofline_v1_vs_v2.csv", index=False)

    fig3, ax3 = plt.subplots(figsize=(9.5, 5.8))
    ai_x = np.logspace(-1, 2.5, 400)
    ax3.loglog(ai_x, np.minimum(peak_6, bw_6 * ai_x), "-", lw=2.2, color="#1f4e79",
               label=f"Techo 6 núcleos FP64 (Π={peak_6:.0f} GFLOPS, β={bw_6:.1f} GB/s)")
    ax3.loglog(ai_x, np.minimum(peak_1, bw_1 * ai_x), "--", lw=1.8, color="#5b9bd5",
               label=f"Techo 1 núcleo FP64 (Π={peak_1:.1f} GFLOPS, β={bw_1:.1f} GB/s)")
    ridge_6 = peak_6 / bw_6
    ax3.axvline(ridge_6, linestyle=":", color="#1f4e79", alpha=0.5)
    ax3.text(ridge_6 * 1.07, peak_6 * 0.65, f"Cresta 6c\nI*={ridge_6:.1f}", fontsize=8.2, color="#1f4e79")

    colors = {"v1_base": "#2ecc71", "v1_512": "#e67e22", "v1_2048": "#c0392b"}
    off1 = {"v1_base": (1.10, 0.90), "v1_512": (0.62, 0.72), "v1_2048": (1.08, 1.05)}
    off6 = {"v1_base": (0.55, 0.72), "v1_512": (0.50, 1.15), "v1_2048": (1.06, 1.12)}

    for preset, sub in df_r.groupby("preset", sort=False):
        c = colors.get(preset, "black")
        r1 = sub[sub["workers"] == 1].iloc[0]
        r6 = sub[sub["workers"] == 6].iloc[0]
        ax3.scatter(r1["ai_total"], r1["gflops_total"], marker="o", s=75, color=c, zorder=5,
                    label=f"{preset}: V1 (p=1) -> V2 (p=6)")
        ax3.scatter(r6["ai_total"], r6["gflops_total"], marker="D", s=80, color=c, zorder=5)
        ax3.annotate("", xy=(r6["ai_total"], r6["gflops_total"]), xytext=(r1["ai_total"], r1["gflops_total"]),
                     arrowprops=dict(arrowstyle="->", color=c, lw=1.5))
        ax3.text(r1["ai_total"] * off1[preset][0], r1["gflops_total"] * off1[preset][1],
                 f"{preset} V1", fontsize=8.2, color=c)
        ax3.text(r6["ai_total"] * off6[preset][0], r6["gflops_total"] * off6[preset][1],
                 f"{preset} V2(p=6)", fontsize=8.2, fontweight="bold", color=c)
        if preset == "v1_2048":
            ax3.scatter(r6["ai_sync"], r6["gflops_sync"], marker="X", s=95, color="#8e44ad", zorder=6,
                        label="Fase All-Reduce + SGD FP64 (p=6, Memory-Bound)")
            ax3.text(r6["ai_sync"] * 1.18, r6["gflops_sync"] * 0.85,
                     f"All-Reduce p=6\n(I={r6['ai_sync']:.2f} FLOP/B)", fontsize=8.2, color="#8e44ad")

    ax3.set(
        xlabel="Intensidad Aritmética I [FLOP / Byte] (FP64)",
        ylabel="Rendimiento Alcanzado [GFLOPS (float64)]",
        title="Modelo Roofline FP64 — V1 Oficial vs V2 Memoria Compartida (i5-12400F)",
        xlim=(0.08, 300),
        ylim=(0.3, 600),
    )
    ax3.grid(True, which="both", linestyle=":", alpha=0.45)
    ax3.legend(loc="lower right", fontsize=8.2)
    fig3.tight_layout()
    fig3.savefig(results_dir / "v1_vs_v2_roofline.png", dpi=160)
    print(f"Gráficas oficiales guardadas en {results_dir}")


if __name__ == "__main__":
    main()
