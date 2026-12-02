"""
Tablas y gráficas de V3 (PyTorch DDP) a partir de los CSV de src/benchmark_v3.py.

Lee los que existan en results/:
  v3_cpu_tiempos.csv        V1 + V3 en CPU (gloo), misma máquina
  v3_cuda_tiempos.csv       V1 (CPU de Kaggle) + V3 en GPU, float64
  v3_cuda_fp32_tiempos.csv  V1 + V3 en GPU, float32 (opcional)

Genera:
  resumen_v3.csv                  tiempos, speedup, eficiencia, Karp-Flatt, % comunicación, Gustafson
  v3_cpu_speedup_eficiencia.png   tiempo, speedup (con Amdahl) y eficiencia en CPU
  v3_cpu_leyes_y_desglose.png     Karp-Flatt, Gustafson-Barsis y cómputo vs comunicación
  v2_vs_v3_speedup.png            speedup de V2 (resumen_v1_vs_v2.csv) junto al de V3 en CPU
  v3_gpu.png                      V1 vs V3 en GPU (si hay CSV de cuda)

Ejecutar desde proyecto/:
  python scripts/plot_v3.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDEN = ["v1_base", "v1_512", "v1_2048"]
NOMBRES = {
    "v1_base": "v1_base (784-128-10, B=128)",
    "v1_512": "v1_512 (784-512-10, B=512)",
    "v1_2048": "v1_2048 (784-2048-10, B=512)",
}
FUENTES = {
    "v3_cpu_tiempos.csv": "cpu",
    "v3_cuda_tiempos.csv": "cuda",
    "v3_cuda_fp32_tiempos.csv": "cuda_fp32",
}


def ajustar_amdahl(p: np.ndarray, s: np.ndarray) -> float:
    """Fracción serial f de Amdahl: promedio de Karp-Flatt para p > 1."""
    m = p > 1
    if not np.any(m):
        return float("nan")
    e = (1.0 / s[m] - 1.0 / p[m]) / (1.0 - 1.0 / p[m])
    return float(np.clip(np.mean(e), 1e-4, 0.999))


def resumir(df: pd.DataFrame, fuente: str) -> pd.DataFrame:
    g = (df.groupby(["preset", "arch", "dtype", "batch_size", "epochs", "variant", "workers", "hardware"],
                    as_index=False)
         .agg(reps=("seconds", "count"), t_mean=("seconds", "mean"), t_std=("seconds", "std"),
              comp_mean=("compute_s", "mean"), sync_mean=("sync_s", "mean"),
              throughput=("throughput_img_s", "mean"), gflops=("gflops", "mean"),
              cpu_over_wall=("cpu_over_wall", "mean"), final_loss=("final_loss", "mean"),
              test_acc=("test_accuracy", "mean"), test_loss=("test_loss", "mean")))
    g["t_std"] = g["t_std"].fillna(0.0)
    filas = []
    for preset, sub in g.groupby("preset", sort=False):
        base = sub[sub["variant"] == "v1_oficial"]
        t1 = float(base["t_mean"].iloc[0]) if not base.empty else np.nan
        for _, r in sub.iterrows():
            p, tp = int(r["workers"]), float(r["t_mean"])
            s = t1 / tp
            alfa = float(r["sync_mean"]) / tp
            # En GPU la referencia para escalar es V3 con 1 GPU (contra V1 en CPU el
            # speedup ya es > p con 1 GPU y Karp-Flatt saldría negativo).
            ref = s
            if fuente.startswith("cuda") and r["variant"] != "v1_oficial":
                una = sub[(sub["variant"] == r["variant"]) & (sub["dtype"] == r["dtype"]) & (sub["workers"] == 1)]
                ref = float(una["t_mean"].iloc[0]) / tp if not una.empty else np.nan
            d = r.to_dict()
            d.update({
                "fuente": fuente,
                "t1_v1": t1,
                "speedup": s,
                "efficiency": s / p,
                "speedup_escalamiento": ref,
                "eficiencia_escalamiento": ref / p,
                "karp_flatt_e": (1.0 / ref - 1.0 / p) / (1.0 - 1.0 / p) if p > 1 else np.nan,
                "sync_pct": 100.0 * alfa,
                "gustafson_speedup": p - alfa * (p - 1),
            })
            filas.append(d)
    res = pd.DataFrame(filas)
    res["_o"] = res["preset"].map({k: i for i, k in enumerate(ORDEN)})
    return res.sort_values(["_o", "variant", "workers"]).drop(columns="_o")


def graficas_cpu(res: pd.DataFrame, out: Path) -> None:
    v3 = res[res["variant"] == "v3_ddp_cpu"]
    ps = sorted(v3["workers"].unique())
    grid = np.linspace(1, max(ps), 100)

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax[1].plot(grid, grid, "--", color="gray", alpha=0.6, label="Ideal S(p) = p")
    ax[1].axhline(1.0, ls=":", color="black", alpha=0.4)
    ax[2].axhline(1.0, ls="--", color="gray", alpha=0.6, label="Ideal E(p) = 1")
    for preset in ORDEN:
        sub = v3[v3["preset"] == preset].sort_values("workers")
        if sub.empty:
            continue
        t1 = float(sub["t1_v1"].iloc[0])
        linea = ax[0].errorbar(sub["workers"], sub["t_mean"], yerr=sub["t_std"], marker="o", capsize=3,
                               label=NOMBRES[preset])
        color = linea[0].get_color()
        ax[0].axhline(t1, color=color, ls=":", alpha=0.7)
        ax[1].plot(sub["workers"], sub["speedup"], marker="o", color=color, label=NOMBRES[preset])
        # Speedup que habría sin all-reduce (solo cómputo): T_V1 / T_sin_comunicación
        ax[1].plot(sub["workers"], t1 / sub["comp_mean"], marker="x", ls="--", color=color, alpha=0.7,
                   label=f"{preset} sin comunicación")
        f = ajustar_amdahl(sub["workers"].to_numpy(float), sub["speedup"].to_numpy(float))
        if f < 0.99:  # con speedup < 1 la fracción serial no tiene sentido
            ax[1].plot(grid, 1.0 / (f + (1.0 - f) / grid), ":", color=color,
                       label=f"Amdahl {preset} (f={f:.2f}, Smáx={1 / f:.2f}x)")
        ax[2].plot(sub["workers"], sub["efficiency"], marker="o", color=color, label=NOMBRES[preset])
    for a in ax:
        a.set_xticks(ps)
        a.grid(True, ls=":", alpha=0.5)
        a.legend(fontsize=7.5)
    hw = v3["hardware"].iloc[0]
    ax[0].set(xlabel="Procesos (p)", ylabel="Tiempo de pared [s]",
              title="V3 DDP en CPU (media ± DE); punteada = V1")
    ax[1].set(xlabel="Procesos (p)", ylabel="S(p) = T_V1 / T_V3(p)",
              title="Speedup (punteada: sin all-reduce)", ylim=(0, max(3.0, 1.3 * (v3["t1_v1"] / v3["comp_mean"]).max())))
    ax[2].set(xlabel="Procesos (p)", ylabel="E(p) = S(p) / p", title="Eficiencia", ylim=(0, 1.15))
    fig.suptitle(f"V3 — PyTorch DDP, backend gloo, 1 hilo por proceso · {hw}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "v3_cpu_speedup_eficiencia.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for preset in ORDEN:
        sub = v3[v3["preset"] == preset].sort_values("workers")
        if sub.empty:
            continue
        m = sub["workers"] > 1
        ax[0].plot(sub.loc[m, "workers"], sub.loc[m, "karp_flatt_e"], marker="s", label=NOMBRES[preset])
        ax[1].plot(sub["workers"], sub["gustafson_speedup"], marker="^", label=NOMBRES[preset])
    ax[1].plot(grid, grid, "--", color="gray", alpha=0.6, label="Ideal")
    ancho = 0.8 / len(ORDEN)
    x = np.arange(len(ps))
    for i, preset in enumerate(ORDEN):
        sub = v3[v3["preset"] == preset].set_index("workers").reindex(ps)
        if sub["t_mean"].isna().all():
            continue
        comp = 100 * sub["comp_mean"] / sub["t_mean"]
        comm = 100 * sub["sync_mean"] / sub["t_mean"]
        c = f"C{i}"
        ax[2].bar(x + i * ancho, comp, ancho, color=c, label=f"{preset}: cómputo")
        ax[2].bar(x + i * ancho, comm, ancho, bottom=comp, color=c, alpha=0.35, hatch="//",
                  edgecolor=c, label=f"{preset}: comunicación")
    ax[2].set_xticks(x + ancho * (len(ORDEN) - 1) / 2, [str(p) for p in ps])
    ax[0].set(xlabel="Procesos (p)", ylabel="e(p)", title="Métrica de Karp-Flatt")
    ax[1].set(xlabel="Procesos (p)", ylabel="S_G(p) = p - α(p-1)", title="Ley de Gustafson-Barsis")
    ax[2].set(xlabel="Procesos (p)", ylabel="% del tiempo", title="Cómputo (sin all-reduce) vs comunicación",
              ylim=(0, 115))
    for a in ax:
        a.grid(True, ls=":", alpha=0.5)
        a.legend(fontsize=7)
    ax[0].set_xticks(ps)
    ax[1].set_xticks(ps)
    fig.tight_layout()
    fig.savefig(out / "v3_cpu_leyes_y_desglose.png", dpi=150)
    plt.close(fig)


def grafica_v2_vs_v3(res: pd.DataFrame, out: Path) -> None:
    ruta_v2 = out / "resumen_v1_vs_v2.csv"
    if not ruta_v2.exists():
        return
    v2 = pd.read_csv(ruta_v2)
    v2 = v2[v2["variant"] == "v2_shm"]
    v3 = res[res["variant"] == "v3_ddp_cpu"]
    hw3 = v3["hardware"].iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    for a, preset in zip(ax, ORDEN):
        s2 = v2[v2["preset"] == preset].sort_values("workers")
        s3 = v3[v3["preset"] == preset].sort_values("workers")
        a.plot(s2["workers"], s2["speedup"], marker="o", label="V2 memoria compartida (i5-12400F)")
        a.plot(s3["workers"], s3["speedup"], marker="s", label=f"V3 DDP gloo ({hw3})")
        a.axhline(1.0, ls=":", color="black", alpha=0.4)
        a.set(title=NOMBRES[preset], xlabel="Procesos (p)")
        a.grid(True, ls=":", alpha=0.5)
        a.legend(fontsize=7.5)
    ax[0].set_ylabel("Speedup frente a V1 de la misma máquina")
    fig.tight_layout()
    fig.savefig(out / "v2_vs_v3_speedup.png", dpi=150)
    plt.close(fig)


def grafica_gpu(res: pd.DataFrame, out: Path) -> None:
    gpu = res[res["fuente"].str.startswith("cuda")]
    if gpu.empty:
        return
    fig, ax = plt.subplots(1, len(ORDEN), figsize=(15.5, 4.8))
    for a, preset in zip(ax, ORDEN):
        sub = gpu[gpu["preset"] == preset]
        if sub.empty:
            a.set_visible(False)
            continue
        etiquetas, tiempos, errores, speedups = [], [], [], []
        v1 = sub[sub["variant"] == "v1_oficial"].head(1)
        for _, r in pd.concat([v1, sub[sub["variant"] != "v1_oficial"]]).iterrows():
            if r["variant"] == "v1_oficial":
                etiquetas.append("V1\n(CPU, 1 hilo)")
            else:
                etiquetas.append(f"V3 {r['workers']} GPU\n{r['dtype']}")
            tiempos.append(r["t_mean"])
            errores.append(r["t_std"])
            speedups.append(r["speedup"])
        barras = a.bar(range(len(tiempos)), tiempos, yerr=errores, capsize=3,
                       color=["gray"] + ["C0"] * (len(tiempos) - 1))
        for b, s in zip(barras, speedups):
            a.annotate(f"{s:.1f}x", (b.get_x() + b.get_width() / 2, b.get_height()),
                       ha="center", va="bottom", fontsize=9)
        a.set_xticks(range(len(tiempos)), etiquetas, fontsize=8)
        a.set(title=NOMBRES[preset], ylabel="Tiempo de pared [s]")
        a.grid(True, axis="y", ls=":", alpha=0.5)
    fig.suptitle(f"V3 en GPU con DDP · {gpu['hardware'].iloc[-1]} (número sobre la barra = speedup vs V1)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "v3_gpu.png", dpi=150)
    plt.close(fig)


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "results"
    partes = []
    for archivo, fuente in FUENTES.items():
        ruta = out / archivo
        if ruta.exists():
            partes.append(resumir(pd.read_csv(ruta), fuente))
            print(f"Leído: {ruta.name}")
    if not partes:
        raise SystemExit("No hay CSV de V3; corre primero src/benchmark_v3.py.")
    res = pd.concat(partes, ignore_index=True)
    res.to_csv(out / "resumen_v3.csv", index=False)

    cols = ["fuente", "preset", "variant", "dtype", "workers", "t_mean", "t_std", "speedup", "efficiency",
            "speedup_escalamiento", "karp_flatt_e", "sync_pct", "gflops", "test_acc"]
    print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cpu = res[res["fuente"] == "cpu"]
    if not cpu.empty:
        graficas_cpu(cpu, out)
        grafica_v2_vs_v3(cpu, out)
    grafica_gpu(res, out)
    print(f"\nGráficas y resumen_v3.csv guardados en {out}")


if __name__ == "__main__":
    main()
