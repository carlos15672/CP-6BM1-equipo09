"""
Genera las tablas resumen y gráficas obligatorias de análisis de rendimiento para V2:
  - Tiempo promedio ± desviación estándar y Throughput (imágenes/s)
  - Speedup S(p) = T_1 / T_p y Eficiencia E(p) = S(p) / p variando p y tamaño del problema
  - Ley de Amdahl, Ley de Gustafson-Barsis y Métrica de Karp-Flatt e(p)
  - Descomposición de tiempo: Cómputo (Forward+Backward) vs Sincronización/All-Reduce

Ejecutar desde la carpeta proyecto/:
  python3 scripts/plot_v2.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fit_amdahl_fraction(p_vals: np.ndarray, s_vals: np.ndarray, max_phys_cores: int = 6) -> float:
    """
    Estima la fracción serial efectiva f de la Ley de Amdahl:
        1 / S(p) = f + (1 - f) / p   =>   f = (1/S(p) - 1/p) / (1 - 1/p)
    promediando sobre 1 < p <= max_phys_cores (núcleos físicos, sin distorsión de SMT).
    """
    mask = (p_vals > 1) & (p_vals <= max_phys_cores)
    if not np.any(mask):
        mask = p_vals > 1
    if not np.any(mask):
        return 0.05
    p_sub = p_vals[mask].astype(float)
    s_sub = s_vals[mask].astype(float)
    e_vals = (1.0 / s_sub - 1.0 / p_sub) / (1.0 - 1.0 / p_sub)
    return float(np.clip(np.mean(e_vals), 1e-4, 0.999))


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    csv_path = base_dir / "results" / "v2_tiempos.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No se encontró {csv_path}. Ejecuta primero: cd proyecto/src && bash ../scripts/run_v2.sh"
        )

    df = pd.read_csv(csv_path)

    group_cols = ["preset", "arch", "n_samples", "batch_size", "epochs", "workers", "variant"]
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
            loss=("final_loss", "mean"),
            test_acc=("test_accuracy", "mean"),
        )
        .sort_values(["preset", "workers"])
    )
    g["t_std"] = g["t_std"].fillna(0.0)
    g["rel_std_pct"] = (g["t_std"] / g["t_mean"]) * 100.0

    # Calcular Speedup, Eficiencia, Karp-Flatt y Gustafson frente a la línea base (p=1 / v1_base)
    rows_enriched = []
    for preset, sub in g.groupby("preset", sort=False):
        base_rows = sub[sub["variant"] == "v1_base"]
        if base_rows.empty:
            base_rows = sub[sub["workers"] == 1]
        if base_rows.empty:
            raise ValueError(f"No hay línea base (p=1 o v1_base) para el tamaño '{preset}'")

        t1 = float(base_rows.iloc[0]["t_mean"])

        for _, row in sub.iterrows():
            p = int(row["workers"])
            tp = float(row["t_mean"])
            sp = t1 / tp
            ef = sp / p
            # Métrica de Karp-Flatt e(p) para p > 1
            if p > 1:
                karp_flatt = (1.0 / sp - 1.0 / p) / (1.0 - 1.0 / p)
            else:
                karp_flatt = np.nan

            # Fracción de sincronización observada en paralelo alpha(p) -> Ley de Gustafson-Barsis
            alpha_p = float(row["sync_mean"]) / tp
            gustafson_sp = p - alpha_p * (p - 1)

            item = row.to_dict()
            item["t1_ref"] = t1
            item["speedup"] = sp
            item["efficiency"] = ef
            item["karp_flatt_e"] = karp_flatt
            item["sync_pct"] = alpha_p * 100.0
            item["gustafson_speedup"] = gustafson_sp
            rows_enriched.append(item)

    res = pd.DataFrame(rows_enriched)
    res_csv = base_dir / "results" / "resumen_v2.csv"
    res.to_csv(res_csv, index=False)

    cols_print = [
        "preset",
        "arch",
        "workers",
        "t_mean",
        "t_std",
        "speedup",
        "efficiency",
        "karp_flatt_e",
        "sync_pct",
        "throughput",
        "cpu_over_wall",
        "test_acc",
    ]
    print("\n=== TABLA RESUMEN DE RENDIMIENTO V2 ===")
    print(res[cols_print].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nResumen guardado en: {res_csv}")

    # =========================================================================
    # FIGURA 1: Tiempo, Speedup y Eficiencia variando núcleos y tamaño
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 3, figsize=(15, 4.6))
    max_p = int(res["workers"].max())
    p_grid = np.linspace(1, max_p, 100)

    axes1[1].plot(p_grid, p_grid, "--", color="gray", alpha=0.7, label="Ideal S(p) = p")
    axes1[2].axhline(1.0, linestyle="--", color="gray", alpha=0.7, label="Ideal E(p) = 1.0")

    for preset, sub in res.groupby("preset", sort=False):
        sub = sub.sort_values("workers")
        label = f"{preset} ({sub['arch'].iloc[0]})"

        axes1[0].errorbar(
            sub["workers"],
            sub["t_mean"],
            yerr=sub["t_std"],
            marker="o",
            capsize=3,
            label=label,
        )
        line = axes1[1].plot(sub["workers"], sub["speedup"], marker="o", label=label)[0]

        # Curva teórica de Ley de Amdahl ajustada para cada tamaño de problema
        f_est = fit_amdahl_fraction(sub["workers"].to_numpy(), sub["speedup"].to_numpy())
        s_amdahl = 1.0 / (f_est + (1.0 - f_est) / p_grid)
        axes1[1].plot(
            p_grid,
            s_amdahl,
            ":",
            color=line.get_color(),
            alpha=0.85,
            label=f"Amdahl {preset} (f={f_est:.3f}, Smáx={1.0/f_est:.2f}x)",
        )

        axes1[2].plot(sub["workers"], sub["efficiency"], marker="o", label=label)

    for ax in axes1:
        ax.set_xticks(sorted(res["workers"].unique()))
        ax.grid(True, linestyle=":", alpha=0.5)

    axes1[0].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Tiempo de pared [s]",
        title="Tiempo de entrenamiento (media ± desv.)",
    )
    axes1[1].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Speedup S(p) = T₁ / Tₚ",
        title="Speedup vs Procesos",
    )
    axes1[2].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Eficiencia E(p) = S(p) / p",
        title="Eficiencia Paralela",
        ylim=(0, 1.15),
    )

    axes1[0].legend(fontsize=8)
    axes1[1].legend(fontsize=8)
    axes1[2].legend(fontsize=8)
    fig1.tight_layout()
    fig1_path = base_dir / "results" / "v2_speedup_eficiencia.png"
    fig1.savefig(fig1_path, dpi=160)

    # =========================================================================
    # FIGURA 2: Karp-Flatt, Gustafson-Barsis y Desglose Cómputo vs Sync
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.6))

    for preset, sub in res.groupby("preset", sort=False):
        sub_gt1 = sub[sub["workers"] > 1].sort_values("workers")
        label = f"{preset} ({sub['arch'].iloc[0]})"
        if not sub_gt1.empty:
            axes2[0].plot(sub_gt1["workers"], sub_gt1["karp_flatt_e"], marker="s", label=label)

        sub_sorted = sub.sort_values("workers")
        axes2[1].plot(
            sub_sorted["workers"],
            sub_sorted["gustafson_speedup"],
            marker="^",
            label=f"Gustafson ({preset})",
        )

    axes2[1].plot(p_grid, p_grid, "--", color="gray", alpha=0.6, label="Lineal p")

    # Barras apiladas de Cómputo vs Sincronización para el modelo más grande disponible
    target_preset = "propuesta" if "propuesta" in res["preset"].values else res["preset"].iloc[-1]
    sub_bar = res[res["preset"] == target_preset].sort_values("workers")
    x_pos = np.arange(len(sub_bar))
    axes2[2].bar(x_pos, sub_bar["comp_mean"], width=0.55, label="Cómputo (Forward+Backward)")
    axes2[2].bar(
        x_pos,
        sub_bar["sync_mean"],
        width=0.55,
        bottom=sub_bar["comp_mean"],
        label="Sincronización + All-Reduce",
    )
    axes2[2].set_xticks(x_pos)
    axes2[2].set_xticklabels([str(w) for w in sub_bar["workers"]])

    axes2[0].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Fracción serial e(p)",
        title="Métrica de Karp-Flatt e(p)",
    )
    axes2[0].set_xticks(sorted(res[res["workers"] > 1]["workers"].unique()))
    axes2[0].grid(True, linestyle=":", alpha=0.5)

    axes2[1].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Speedup escalado S_G(p)",
        title="Ley de Gustafson-Barsis",
    )
    axes2[1].set_xticks(sorted(res["workers"].unique()))
    axes2[1].grid(True, linestyle=":", alpha=0.5)

    axes2[2].set(
        xlabel="Procesos / Hilos (p)",
        ylabel="Tiempo promedio [s]",
        title=f"Desglose Cómputo vs Sync ({target_preset})",
    )
    axes2[2].grid(True, axis="y", linestyle=":", alpha=0.5)

    axes2[0].legend(fontsize=8)
    axes2[1].legend(fontsize=8)
    axes2[2].legend(fontsize=8)
    fig2.tight_layout()
    fig2_path = base_dir / "results" / "v2_leyes_y_desglose.png"
    fig2.savefig(fig2_path, dpi=160)

    print(f"Gráficas guardadas en:\n  - {fig1_path}\n  - {fig2_path}")


if __name__ == "__main__":
    main()
