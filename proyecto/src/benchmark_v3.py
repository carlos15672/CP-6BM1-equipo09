"""
Batería experimental de V3 (PyTorch DDP) frente a V1, con el mismo protocolo
que benchmark_v1_vs_v2.py:
  - Calentamiento descartado + 5 repeticiones con las semillas oficiales 42..46.
  - Mismos tres tamaños de problema (v1_base, v1_512, v1_2048), float64, lr 0.01.
  - V1 se mide en la misma máquina para que el speedup sea T1(V1) / Tp(V3).
  - Cada punto de V3 se mide dos veces: normal (con all-reduce) y sin
    comunicación (no_sync). La diferencia es el costo de comunicar gradientes.
  - Se comprueba que V3 da la misma pérdida y exactitud que V1 en cada semilla.

Ejecutar desde proyecto/src:
  python benchmark_v3.py --device cpu                  # p = 1, 2, 4, 6, 8 (gloo)
  python benchmark_v3.py --device cuda                 # p = 1..#GPUs (Kaggle: nccl)
  python benchmark_v3.py --device cuda --dtype float32 --salida ../results/v3_cuda_fp32_tiempos.csv
"""

from __future__ import annotations
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
             "TF_NUM_INTEROP_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

# mlp_v1_secuencial oculta las GPUs al importarse; se restauran para V3.
_gpus_visibles = os.environ.get("CUDA_VISIBLE_DEVICES")
import mlp_v1_secuencial as v1
if _gpus_visibles is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpus_visibles
from mlp_core import flops_per_epoch
from mlp_v3_ddp import entrenar_v3

EXPERIMENTOS = {
    "v1_base": {"oculta": 128, "batch_size": 128, "epochs": 5},
    "v1_512": {"oculta": 512, "batch_size": 512, "epochs": 3},
    "v1_2048": {"oculta": 2048, "batch_size": 512, "epochs": 2},
}
CAMPOS = [
    "variant", "preset", "arch", "dtype", "n_samples", "batch_size", "epochs",
    "workers", "rep", "seed", "seconds", "compute_s", "sync_s",
    "throughput_img_s", "gflops", "cpu_over_wall",
    "final_loss", "test_accuracy", "test_loss", "hardware",
]


def nombre_hardware(device: str) -> str:
    if device == "cuda":
        return f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}"
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def medir_v1(X_train, y_train, X_test, y_test, preset, exp, escribir, hw) -> dict:
    """Línea base V1 (1 hilo) en esta máquina; regresa las métricas por semilla."""
    n = len(X_train)
    capas = [v1.ENTRADA, exp["oculta"], v1.SALIDA]
    flops = flops_per_epoch(n, capas) * exp["epochs"]
    refs = {}
    with threadpool_limits(limits=1):
        v1.comprobar_hilos()
        v1.entrenar(X_train, y_train, semilla=0, epocas=1, batch_size=exp["batch_size"], oculta=exp["oculta"])
        for rep, sem in enumerate(v1.SEMILLAS, start=1):
            c0 = time.process_time()
            p, info = v1.entrenar(X_train, y_train, semilla=sem, epocas=exp["epochs"],
                                  batch_size=exp["batch_size"], oculta=exp["oculta"])
            cpu = time.process_time() - c0
            ev = v1.evaluar(X_test, y_test, p)
            t = info["tiempo_s"]
            refs[sem] = (info["loss_final"], ev["test_loss"], ev["accuracy_pct"])
            escribir({
                "variant": "v1_oficial", "preset": preset, "arch": "-".join(map(str, capas)),
                "dtype": "float64", "n_samples": n, "batch_size": exp["batch_size"],
                "epochs": exp["epochs"], "workers": 1, "rep": rep, "seed": sem,
                "seconds": f"{t:.6f}", "compute_s": f"{t:.6f}", "sync_s": "0.000000",
                "throughput_img_s": f"{n * exp['epochs'] / t:.2f}", "gflops": f"{flops / t / 1e9:.3f}",
                "cpu_over_wall": f"{cpu / t:.2f}", "final_loss": f"{info['loss_final']:.6f}",
                "test_accuracy": f"{ev['accuracy_pct']:.2f}", "test_loss": f"{ev['test_loss']:.6f}",
                "hardware": hw,
            })
            print(f"     V1 rep {rep}/5 (sem={sem}) | {t:.4f} s | acc={ev['accuracy_pct']:.2f}%", flush=True)
    return refs


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark V3 (DDP) vs V1.")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--workers", type=str, default=None, help="Lista de p, ej. 1,2,4,8.")
    ap.add_argument("--experimentos", type=str, default="v1_base,v1_512,v1_2048")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--sin-v1", action="store_true", help="No medir V1 (no habrá comprobación ni speedup).")
    ap.add_argument("--salida", type=str, default=None, help="CSV de salida.")
    args = ap.parse_args()

    if args.workers:
        workers = [int(w) for w in args.workers.split(",")]
    elif args.device == "cuda":
        workers = list(range(1, torch.cuda.device_count() + 1))
    else:
        workers = [p for p in (1, 2, 4, 6, 8) if p <= (os.cpu_count() or 1)]

    resultados = Path(__file__).resolve().parent.parent / "results"
    resultados.mkdir(parents=True, exist_ok=True)
    sufijo = "" if args.dtype == "float64" else "_fp32"
    salida = Path(args.salida) if args.salida else resultados / f"v3_{args.device}{sufijo}_tiempos.csv"
    hw = nombre_hardware(args.device)
    print(f"Hardware: {hw} | p = {workers} | dtype = {args.dtype} | salida: {salida}")

    X_train, y_train, X_test, y_test = v1.cargar_datos()
    if args.dtype == "float32":
        X_v3, Xt_v3 = X_train.astype(np.float32), X_test.astype(np.float32)
    else:
        X_v3, Xt_v3 = X_train, X_test
    n = len(X_train)

    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()

        def escribir(fila):
            w.writerow(fila)
            f.flush()

        for preset in args.experimentos.split(","):
            exp = EXPERIMENTOS[preset]
            capas = [v1.ENTRADA, exp["oculta"], v1.SALIDA]
            arch = "-".join(map(str, capas))
            flops = flops_per_epoch(n, capas) * exp["epochs"]
            print(f"\n=== {preset}: {arch}, batch {exp['batch_size']}, {exp['epochs']} épocas ===", flush=True)

            refs = None
            if not args.sin_v1:
                print("  -> V1 (1 hilo, calentamiento + 5 semillas)", flush=True)
                refs = medir_v1(X_train, y_train, X_test, y_test, preset, exp, escribir, hw)

            comun = dict(epochs=exp["epochs"], batch_size=exp["batch_size"], lr=v1.LEARNING_RATE,
                         seeds=v1.SEMILLAS, warmup=True, device=args.device)
            for p in workers:
                print(f"  -> V3 {args.device} p={p} (con all-reduce y sin comunicación)", flush=True)
                con = entrenar_v3(X_v3, y_train, Xt_v3, y_test, capas, workers=p, **comun)["runs"]
                sin = entrenar_v3(X_v3, y_train, Xt_v3, y_test, capas, workers=p,
                                  sin_comunicacion=True, **comun)["runs"]
                for r, r_sin in zip(con, sin):
                    if refs is not None:
                        loss_v1, tloss_v1, acc_v1 = refs[r["seed"]]
                        if args.dtype == "float64":
                            np.testing.assert_allclose(r["final_loss"], loss_v1, rtol=1e-10, atol=1e-12)
                            np.testing.assert_allclose(r["test_loss"], tloss_v1, rtol=1e-10, atol=1e-12)
                            assert abs(r["test_accuracy"] - acc_v1) < 1e-9, (
                                f"{preset} p={p} semilla {r['seed']}: V3={r['test_accuracy']} V1={acc_v1}")
                        else:
                            print(f"     semilla {r['seed']}: dif. acc vs V1 = {r['test_accuracy'] - acc_v1:+.2f} "
                                  f"puntos | dif. loss = {r['final_loss'] - loss_v1:+.2e}")
                    t, t_sin = r["seconds"], r_sin["seconds"]
                    escribir({
                        "variant": f"v3_ddp_{args.device}", "preset": preset, "arch": arch,
                        "dtype": args.dtype, "n_samples": n, "batch_size": exp["batch_size"],
                        "epochs": exp["epochs"], "workers": p, "rep": r["rep"], "seed": r["seed"],
                        "seconds": f"{t:.6f}", "compute_s": f"{t_sin:.6f}",
                        "sync_s": f"{max(0.0, t - t_sin):.6f}",
                        "throughput_img_s": f"{r['throughput_img_s']:.2f}", "gflops": f"{flops / t / 1e9:.3f}",
                        "cpu_over_wall": f"{r['cpu_over_wall']:.2f}", "final_loss": f"{r['final_loss']:.6f}",
                        "test_accuracy": f"{r['test_accuracy']:.2f}", "test_loss": f"{r['test_loss']:.6f}",
                        "hardware": hw,
                    })
                ts = np.array([r["seconds"] for r in con])
                tsin = np.array([r["seconds"] for r in sin])
                ok = " | mismos resultados que V1 [OK]" if refs is not None and args.dtype == "float64" else ""
                print(f"     {ts.mean():.4f} ± {ts.std(ddof=1):.4f} s | sin comunicación "
                      f"{tsin.mean():.4f} s{ok}", flush=True)

    print(f"\nResultados guardados en: {salida}")


if __name__ == "__main__":
    main()
