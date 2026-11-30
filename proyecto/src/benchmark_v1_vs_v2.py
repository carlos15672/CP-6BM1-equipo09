"""
Batería experimental oficial V1 (Secuencial) vs V2 (Memoria Compartida).

Ejecuta directamente el código oficial de V1 (`mlp_v1_secuencial.py`) y lo compara
frente a V2 (`mlp_v2_shm.py`) en la misma máquina bajo condiciones idénticas:
  - Mismas 5 semillas oficiales: SEMILLAS = (42, 43, 44, 45, 46) + calentamiento descartado
  - Misma precisión `float64`, misma tasa de aprendizaje (0.01), misma pérdida LogSumExp
  - BLAS verificado a 1 hilo (`threadpool_limits(limits=1)` + `comprobar_hilos()`)
  - Variación de núcleos/hilos: p = 2, 4, 6, 8, 12 frente a V1 (p = 1)
  - Variación de tamaño del problema sobre la misma arquitectura de V1 (784 -> oculta -> 10):
      1. v1_base  : 784-128-10,  batch=128, 5 épocas (configuración exacta por defecto de V1)
      2. v1_512   : 784-512-10,  batch=512, 3 épocas (4x neuronas ocultas y 4x lote)
      3. v1_2048  : 784-2048-10, batch=512, 2 épocas (16x neuronas ocultas y 4x lote)
  - Además ejecuta el perfilado oficial por las 8 etapas de `mlp_v1_secuencial.py`
    en `v1_base` (5 semillas) y guarda `results/v1_perfilado_oficial.csv`.

Ejecutar desde proyecto/src:
  python3 benchmark_v1_vs_v2.py
"""

from __future__ import annotations
import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ[_var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"

import csv
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

import mlp_v1_secuencial as v1
from mlp_core import flops_per_epoch
from mlp_v2_shm import train_v2_shared_memory


EXPERIMENTS = [
    {"preset": "v1_base", "oculta": 128, "batch_size": 128, "epochs": 5},
    {"preset": "v1_512", "oculta": 512, "batch_size": 512, "epochs": 3},
    {"preset": "v1_2048", "oculta": 2048, "batch_size": 512, "epochs": 2},
]
WORKERS_LIST = (2, 4, 6, 8, 12)


def run_v1_official_profile(X_train, y_train, results_dir: Path) -> None:
    """Ejecuta el perfilado oficial de las 8 etapas de mlp_v1_secuencial.py (5 semillas)."""
    print("\n=== Perfilado oficial de V1 (784->128->10, batch=128, 5 épocas, 5 semillas) ===")
    with threadpool_limits(limits=1):
        v1.comprobar_hilos()
        # Calentamiento
        v1.calcular_gradientes(X_train[: v1.BATCH_SIZE], y_train[: v1.BATCH_SIZE], v1.inicializar(0))
        perfiles = []
        for rep, sem in enumerate(v1.SEMILLAS, start=1):
            _, info = v1.entrenar(X_train, y_train, semilla=sem, perfilado=True)
            perfiles.append(info)
            print(
                f"  V1 perfilado | rep {rep}/5 (semilla {sem}) | "
                f"{info['tiempo_s']:.4f} s | loss {info['loss_final']:.6f}",
                flush=True,
            )

    out_csv = results_dir / "v1_perfilado_oficial.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["etapa", "promedio_s", "desviacion_s", "promedio_pct", "desviacion_pct"])
        for etapa in v1.ETAPAS:
            secs = [r["perfil_s"][etapa] for r in perfiles]
            pcts = [100.0 * r["perfil_s"][etapa] / r["tiempo_s"] for r in perfiles]
            w.writerow([
                etapa,
                float(np.mean(secs)),
                float(np.std(secs, ddof=1)),
                float(np.mean(pcts)),
                float(np.std(pcts, ddof=1)),
            ])
    print(f"  Perfilado oficial guardado en: {out_csv}")


def main() -> None:
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        v1.comprobar_hilos()
        v1.verificar_correctitud()
    print("V1 --self-test y límite BLAS (1 hilo) verificados correctamente.")

    X_train, y_train, X_test, y_test = v1.cargar_datos()
    n_samples = len(X_train)

    # 1) Perfilado oficial de V1
    run_v1_official_profile(X_train, y_train, results_dir)

    # 2) Comparativa oficial V1 vs V2 (mismas 5 semillas 42..46)
    out_csv = results_dir / "v1_vs_v2_tiempos.csv"
    fieldnames = [
        "variant", "preset", "arch", "dtype", "n_samples", "batch_size", "epochs",
        "workers", "rep", "seed", "seconds", "compute_s", "sync_s",
        "throughput_img_s", "gflops", "cpu_over_wall",
        "final_loss", "test_accuracy", "test_loss",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for exp in EXPERIMENTS:
            preset = exp["preset"]
            oculta = exp["oculta"]
            batch_size = exp["batch_size"]
            epochs = exp["epochs"]
            layer_sizes = [v1.ENTRADA, oculta, v1.SALIDA]
            arch_tag = f"{v1.ENTRADA}-{oculta}-{v1.SALIDA}"
            total_flops = flops_per_epoch(n_samples, layer_sizes) * epochs

            print(
                f"\n============================================================\n"
                f" Experimento oficial: {preset} ({arch_tag}, batch={batch_size}, "
                f"épocas={epochs}, float64, semillas={v1.SEMILLAS})\n"
                f"============================================================",
                flush=True,
            )

            # --- Línea base V1 oficial (mlp_v1_secuencial.entrenar) ---
            print("  -> Ejecutando V1 oficial (1 hilo, warm-up + 5 semillas)...", flush=True)
            v1_refs = {}
            with threadpool_limits(limits=1):
                v1.comprobar_hilos()
                # Calentamiento descartado (1 época con semilla 0)
                v1.entrenar(
                    X_train, y_train, semilla=0, perfilado=False,
                    epocas=1, batch_size=batch_size, oculta=oculta,
                )
                for rep, sem in enumerate(v1.SEMILLAS, start=1):
                    c0 = time.process_time()
                    p_v1, info_v1 = v1.entrenar(
                        X_train, y_train, semilla=sem, perfilado=False,
                        epocas=epochs, batch_size=batch_size, oculta=oculta,
                    )
                    c_dur = time.process_time() - c0
                    ev_v1 = v1.evaluar(X_test, y_test, p_v1)

                    t_s = info_v1["tiempo_s"]
                    v1_refs[sem] = (info_v1["loss_final"], ev_v1["accuracy_pct"], ev_v1["test_loss"])

                    writer.writerow({
                        "variant": "v1_oficial",
                        "preset": preset,
                        "arch": arch_tag,
                        "dtype": "float64",
                        "n_samples": n_samples,
                        "batch_size": batch_size,
                        "epochs": epochs,
                        "workers": 1,
                        "rep": rep,
                        "seed": sem,
                        "seconds": f"{t_s:.6f}",
                        "compute_s": f"{t_s:.6f}",
                        "sync_s": "0.000000",
                        "throughput_img_s": f"{(n_samples * epochs) / t_s:.2f}",
                        "gflops": f"{(total_flops / t_s) / 1e9:.3f}",
                        "cpu_over_wall": f"{c_dur / t_s:.2f}",
                        "final_loss": f"{info_v1['loss_final']:.6f}",
                        "test_accuracy": f"{ev_v1['accuracy_pct']:.2f}",
                        "test_loss": f"{ev_v1['test_loss']:.6f}",
                    })
                    f.flush()
                    print(
                        f"     V1 rep {rep}/5 (sem={sem}) | {t_s:.4f}s | "
                        f"loss={info_v1['loss_final']:.6f} | acc={ev_v1['accuracy_pct']:.2f}%",
                        flush=True,
                    )

            # --- V2 Memoria Compartida variando p = 2, 4, 6, 8, 12 ---
            for p in WORKERS_LIST:
                print(f"  -> Ejecutando V2 memoria compartida (p={p}, warm-up + 5 semillas)...", flush=True)
                res_v2 = train_v2_shared_memory(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    layer_sizes=layer_sizes,
                    num_workers=p,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=v1.LEARNING_RATE,
                    momentum=0.0,
                    init_mode="normal001",
                    seeds=v1.SEMILLAS,
                    shuffle=False,
                    warmup=True,
                )

                # Verificar equivalencia exacta contra V1 en las 5 semillas
                for r in res_v2["runs"]:
                    ref_loss, ref_acc, ref_tloss = v1_refs[r["seed"]]
                    np.testing.assert_allclose(r["final_loss"], ref_loss, rtol=1e-10, atol=1e-12)
                    np.testing.assert_allclose(r["test_loss"], ref_tloss, rtol=1e-10, atol=1e-12)
                    assert abs(r["test_accuracy"] - ref_acc) == 0.0, (
                        f"Accuracy distinta en {preset} p={p} sem={r['seed']}: "
                        f"V1={ref_acc} vs V2={r['test_accuracy']}"
                    )

                    writer.writerow({
                        "variant": "v2_shm",
                        "preset": preset,
                        "arch": arch_tag,
                        "dtype": "float64",
                        "n_samples": n_samples,
                        "batch_size": batch_size,
                        "epochs": epochs,
                        "workers": p,
                        "rep": r["rep"],
                        "seed": r["seed"],
                        "seconds": f"{r['seconds']:.6f}",
                        "compute_s": f"{r['compute_s']:.6f}",
                        "sync_s": f"{r['sync_s']:.6f}",
                        "throughput_img_s": f"{r['throughput_img_s']:.2f}",
                        "gflops": f"{r['gflops']:.3f}",
                        "cpu_over_wall": f"{r['cpu_over_wall']:.2f}",
                        "final_loss": f"{r['final_loss']:.6f}",
                        "test_accuracy": f"{r['test_accuracy']:.2f}",
                        "test_loss": f"{r['test_loss']:.6f}",
                    })
                f.flush()
                t_mean = float(np.mean([r["seconds"] for r in res_v2["runs"]]))
                t_std = float(np.std([r["seconds"] for r in res_v2["runs"]], ddof=1))
                print(
                    f"     V2 (p={p:2d}) | {t_mean:.4f} ± {t_std:.4f} s | "
                    f"equivalencia 5/5 semillas verificada [OK]",
                    flush=True,
                )

    print(f"\nBenchmark oficial completado y guardado en: {out_csv}")


if __name__ == "__main__":
    main()
