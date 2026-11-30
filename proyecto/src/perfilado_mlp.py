"""
Perfilado detallado por etapas de la línea base secuencial (H1 / Reporte Final).

Mide con reloj monotónico de alta resolución (`time.perf_counter()`) y BLAS restringido
a 1 hilo (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) dónde se consume el tiempo de ejecución
durante el entrenamiento secuencial del MLP sobre Fashion-MNIST:
  1. Extracción y preparación de lotes (Batch slicing)
  2. Forward — Multiplicaciones matriciales densas (GEMM: A @ W + b)
  3. Forward — Activaciones ReLU y Softmax
  4. Cálculo de función de pérdida (Cross-Entropy)
  5. Backward — Gradientes matriciales densos (GEMM: A.T @ dZ y dZ @ W.T)
  6. Backward — Derivada de ReLU y reducción de sesgos db
  7. Actualización de pesos (SGD / Momento)

Ejecutar desde proyecto/src:
  python3 perfilado_mlp.py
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

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataset import load_fashion_mnist
from mlp_core import build_param_layout, init_parameters, parse_layers, softmax, unpack_views
from mlp_v2_shm import PRESETS


STAGE_KEYS = [
    "batch_prep",
    "forward_gemm",
    "forward_act_softmax",
    "loss_eval",
    "backward_gemm",
    "backward_act_bias",
    "sgd_update",
]

STAGE_LABELS = {
    "batch_prep": "Preparación de lote",
    "forward_gemm": "Forward GEMM (A @ W + b)",
    "forward_act_softmax": "Forward ReLU + Softmax",
    "loss_eval": "Pérdida Cross-Entropy",
    "backward_gemm": "Backward GEMM (dW y dA)",
    "backward_act_bias": "Backward ReLU' + sesgos db",
    "sgd_update": "Actualización SGD / Momento",
}


def profile_one_epoch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    layer_sizes: list[int],
    batch_size: int,
    lr: float,
    momentum: float,
    init_mode: str,
    seed: int = 42,
) -> dict[str, float]:
    dtype = X_train.dtype
    layout, total_params = build_param_layout(layer_sizes)
    params = init_parameters(layer_sizes, seed=seed, init_mode=init_mode, dtype=dtype)
    vel = np.zeros_like(params)
    grads = np.zeros_like(params)

    W_views, b_views = unpack_views(params, layout)
    dW_views, db_views = unpack_views(grads, layout)

    lr_t = dtype.type(lr)
    mom_t = dtype.type(momentum)
    num_layers = len(W_views)
    n_samples = len(X_train)

    timers = {k: 0.0 for k in STAGE_KEYS}
    t_cpu0 = time.process_time()
    t_wall0 = time.perf_counter()

    for start in range(0, n_samples, batch_size):
        # 1. Extracción del mini-lote
        t0 = time.perf_counter()
        X_b = X_train[start : start + batch_size]
        y_b = y_train[start : start + batch_size]
        m = len(X_b)
        t1 = time.perf_counter()
        timers["batch_prep"] += t1 - t0

        activations = [X_b]
        pre_activations = []
        a = X_b

        # 2 y 3. Forward pass (capas ocultas + capa de salida)
        for l_idx in range(num_layers - 1):
            t0 = time.perf_counter()
            z = a @ W_views[l_idx] + b_views[l_idx]
            t1 = time.perf_counter()
            timers["forward_gemm"] += t1 - t0

            pre_activations.append(z)
            a = np.maximum(0, z)
            activations.append(a)
            t2 = time.perf_counter()
            timers["forward_act_softmax"] += t2 - t1

        t0 = time.perf_counter()
        z_out = a @ W_views[-1] + b_views[-1]
        t1 = time.perf_counter()
        timers["forward_gemm"] += t1 - t0

        probs = softmax(z_out)
        t2 = time.perf_counter()
        timers["forward_act_softmax"] += t2 - t1

        # 4. Pérdida (Cross-Entropy)
        _loss = -np.mean(np.log(probs[np.arange(m), y_b] + 1e-8))
        t3 = time.perf_counter()
        timers["loss_eval"] += t3 - t2

        # 5 y 6. Backward pass
        dz = probs
        dz[np.arange(m), y_b] -= 1.0
        dz /= float(m)
        t4 = time.perf_counter()
        timers["backward_act_bias"] += t4 - t3

        for l_idx in range(num_layers - 1, -1, -1):
            a_prev = activations[l_idx]

            t0 = time.perf_counter()
            np.matmul(a_prev.T, dz, out=dW_views[l_idx])
            t1 = time.perf_counter()
            timers["backward_gemm"] += t1 - t0

            np.sum(dz, axis=0, keepdims=True, out=db_views[l_idx])
            t2 = time.perf_counter()
            timers["backward_act_bias"] += t2 - t1

            if l_idx > 0:
                da_prev = dz @ W_views[l_idx].T
                t3 = time.perf_counter()
                timers["backward_gemm"] += t3 - t2

                da_prev *= (pre_activations[l_idx - 1] > 0)
                dz = da_prev
                t4 = time.perf_counter()
                timers["backward_act_bias"] += t4 - t3

        # 7. Actualización SGD / Momento
        t0 = time.perf_counter()
        if momentum > 0.0:
            vel *= mom_t
            vel += grads
            params -= lr_t * vel
        else:
            params -= lr_t * grads
        t1 = time.perf_counter()
        timers["sgd_update"] += t1 - t0

    timers["total_wall"] = time.perf_counter() - t_wall0
    timers["cpu_over_wall"] = (time.process_time() - t_cpu0) / timers["total_wall"]
    return timers


import sys


def main() -> None:
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "perfilado_v1_resumen.csv"

    if "--replot" in sys.argv and out_csv.exists():
        summary = pd.read_csv(out_csv)
    else:
        presets_to_profile = ["v1_actual", "chico", "mediano", "propuesta"]
        reps = 5
        rows = []

        print("=== Perfilado de Línea Base Secuencial (1 época = 60,000 imágenes, 5 reps + warm-up) ===")

        for preset_name in presets_to_profile:
            cfg = PRESETS[preset_name]
            layer_sizes = parse_layers(cfg["layers"])
            dtype = np.float32 if cfg["dtype"] == "float32" else np.float64
            (X_tr, y_tr), _ = load_fashion_mnist(dtype=dtype, n_train=60000)

            # Calentamiento (descartado)
            _ = profile_one_epoch(
                X_tr, y_tr, layer_sizes, cfg["batch_size"], cfg["lr"], cfg["momentum"], cfg["init"]
            )

            for r in range(1, reps + 1):
                t_dict = profile_one_epoch(
                    X_tr, y_tr, layer_sizes, cfg["batch_size"], cfg["lr"], cfg["momentum"], cfg["init"]
                )
                row = {
                    "preset": preset_name,
                    "arch": "-".join(str(x) for x in layer_sizes),
                    "dtype": cfg["dtype"],
                    "batch_size": cfg["batch_size"],
                    "rep": r,
                }
                row.update(t_dict)
                rows.append(row)

        df = pd.DataFrame(rows)
        raw_csv = results_dir / "perfilado_v1_raw.csv"
        df.to_csv(raw_csv, index=False)

        agg_cols = STAGE_KEYS + ["total_wall", "cpu_over_wall"]
        summary = df.groupby(["preset", "arch", "dtype", "batch_size"], as_index=False, sort=False)[agg_cols].mean()

        for k in STAGE_KEYS:
            summary[f"{k}_pct"] = (summary[k] / summary["total_wall"]) * 100.0
        summary["gemm_total_pct"] = summary["forward_gemm_pct"] + summary["backward_gemm_pct"]
        summary["parallelizable_batch_pct"] = 100.0 - summary["sgd_update_pct"] - summary["batch_prep_pct"]

        summary.to_csv(out_csv, index=False)

    print("\nDistribución porcentual del tiempo por etapa (%):")
    pct_cols = ["preset", "arch", "total_wall"] + [f"{k}_pct" for k in STAGE_KEYS] + ["gemm_total_pct"]
    print(summary[pct_cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # --- Gráfica de barras horizontales apiladas + pastel del modelo propuesta ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    y_pos = np.arange(len(summary))
    left = np.zeros(len(summary))
    colors = ["#7f8c8d", "#2980b9", "#5dade2", "#f39c12", "#27ae60", "#82e0aa", "#e74c3c"]

    for k, color in zip(STAGE_KEYS, colors):
        vals = summary[f"{k}_pct"].to_numpy()
        axes[0].barh(y_pos, vals, left=left, height=0.55, label=STAGE_LABELS[k], color=color)
        left += vals

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r.preset}\n({r.arch})" for _, r in summary.iterrows()])
    axes[0].set_xlabel("Porcentaje del tiempo total por época [%]")
    axes[0].set_xlim(0, 100)
    axes[0].set_title("Perfilado Secuencial V1 por Etapas (1 hilo)")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)

    # Desglose en segundos y % para el modelo de Propuesta.md
    prop_row = summary[summary["preset"] == "propuesta"].iloc[0]
    sec_vals = [prop_row[k] for k in STAGE_KEYS]
    short_names = [
        "Prep. lote",
        "Fwd GEMM",
        "Fwd ReLU/Softmax",
        "Loss",
        "Bwd GEMM",
        "Bwd ReLU'/db",
        "Update SGD+Mom",
    ]
    bars = axes[1].bar(short_names, sec_vals, color=colors)
    axes[1].set_ylabel("Tiempo promedio por época [s]")
    axes[1].set_title(
        f"Cuello de botella en {prop_row['arch']} (GEMM = {prop_row['gemm_total_pct']:.1f}%)"
    )
    axes[1].tick_params(axis="x", rotation=28)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)

    for bar, k in zip(bars, STAGE_KEYS):
        pct = prop_row[f"{k}_pct"]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(sec_vals) * 0.015,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_ylim(0, max(sec_vals) * 1.15)

    fig.tight_layout()
    fig_path = results_dir / "v1_perfilado_etapas.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(f"\nArchivos guardados:\n  - {out_csv}\n  - {fig_path}")


if __name__ == "__main__":
    main()
