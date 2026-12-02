"""
Verificación de que V3 (PyTorch DDP) da los mismos resultados que V1.

Compara contra mlp_v1_secuencial.entrenar() en float64:
  1. Semilla 42, 784-128-10, batch 128, 5 épocas, variando p en CPU (gloo).
  2. Las 5 semillas oficiales (42..46) con p = 4.
  3. Problema más grande (784-1024-10, batch 512, 2 épocas) con p = 4.
  4. Si hay GPU: lo mismo del paso 1 en cuda (nccl o gloo), también en float64.

PyTorch usa MKL/cuBLAS y V1 usa OpenBLAS, así que el orden de las sumas no es
el mismo y no esperamos igualdad bit a bit: las tolerancias son las mismas que
usa V1 en sus propias pruebas (rtol=1e-10, atol=1e-12) y la exactitud en prueba
debe ser idéntica.

Ejecutar desde proyecto/src:
  python verificar_v1_v3.py            # CPU (y GPU si está disponible)
  python verificar_v1_v3.py --solo-gpu # solo el paso 4 (Kaggle)
"""

from __future__ import annotations
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

# mlp_v1_secuencial oculta las GPUs al importarse (CUDA_VISIBLE_DEVICES=-1);
# aquí las volvemos a mostrar para poder probar V3 en cuda.
_gpus_visibles = os.environ.get("CUDA_VISIBLE_DEVICES")
import mlp_v1_secuencial as v1
if _gpus_visibles is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpus_visibles
from mlp_v3_ddp import entrenar_v3

RTOL, ATOL = 1e-10, 1e-12


def _vector_v1(parametros) -> np.ndarray:
    return np.concatenate([p.ravel() for p in parametros])


def _v1(X_train, y_train, X_test, y_test, semilla, **kw):
    with threadpool_limits(limits=1):
        p, info = v1.entrenar(X_train, y_train, semilla=semilla, perfilado=False, **kw)
        ev = v1.evaluar(X_test, y_test, p)
    return _vector_v1(p), info, ev


def _comparar(etiqueta, w_v1, info_v1, ev_v1, r) -> None:
    dw = float(np.max(np.abs(w_v1 - r["params"])))
    dl = float(np.max(np.abs(np.array(info_v1["loss_epocas"]) - np.array(r["epoch_losses"]))))
    np.testing.assert_allclose(r["params"], w_v1, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(r["epoch_losses"], info_v1["loss_epocas"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(r["test_loss"], ev_v1["test_loss"], rtol=RTOL, atol=ATOL)
    assert abs(r["test_accuracy"] - ev_v1["accuracy_pct"]) < 1e-9, (
        f"{etiqueta}: accuracy V3={r['test_accuracy']} vs V1={ev_v1['accuracy_pct']}")
    print(f"  {etiqueta:28} | {r['seconds']:7.3f} s | loss={r['final_loss']:.6f} | "
          f"acc={r['test_accuracy']:.2f}% | max|dW|={dw:.1e} | max|dL|={dl:.1e} -> [OK]", flush=True)


def main() -> None:
    solo_gpu = "--solo-gpu" in sys.argv[1:]
    X_train, y_train, X_test, y_test = v1.cargar_datos()
    capas = [v1.ENTRADA, v1.OCULTA, v1.SALIDA]
    base = dict(epochs=v1.EPOCAS, batch_size=v1.BATCH_SIZE, lr=v1.LEARNING_RATE)

    print(f"=== V1 de referencia: semilla 42, {v1.ENTRADA}-{v1.OCULTA}-{v1.SALIDA}, "
          f"batch {v1.BATCH_SIZE}, {v1.EPOCAS} épocas, float64 ===")
    w42, info42, ev42 = _v1(X_train, y_train, X_test, y_test, 42)
    print(f"  V1 | {info42['tiempo_s']:.3f} s | loss={info42['loss_final']:.6f} | "
          f"acc={ev42['accuracy_pct']:.2f}%")

    if not solo_gpu:
        nucleos = os.cpu_count() or 1
        print("\n=== [1] V3 en CPU (gloo) variando p ===")
        for p in [q for q in (1, 2, 4, 6, 8) if q <= nucleos]:
            r = entrenar_v3(X_train, y_train, X_test, y_test, capas, workers=p, device="cpu",
                            seeds=[42], **base)["runs"][0]
            _comparar(f"V3 cpu p={p}", w42, info42, ev42, r)

        print(f"\n=== [2] Las 5 semillas {v1.SEMILLAS} con p=4 ===")
        res = entrenar_v3(X_train, y_train, X_test, y_test, capas, workers=4, device="cpu",
                          seeds=v1.SEMILLAS, **base)["runs"]
        for r in res:
            w, info, ev = _v1(X_train, y_train, X_test, y_test, r["seed"])
            _comparar(f"semilla {r['seed']} p=4", w, info, ev, r)

        print("\n=== [3] Problema más grande: 784-1024-10, batch 512, 2 épocas, p=4 ===")
        w, info, ev = _v1(X_train, y_train, X_test, y_test, 42, epocas=2, batch_size=512, oculta=1024)
        r = entrenar_v3(X_train, y_train, X_test, y_test, [v1.ENTRADA, 1024, v1.SALIDA], workers=4,
                        device="cpu", seeds=[42], epochs=2, batch_size=512, lr=v1.LEARNING_RATE)["runs"][0]
        _comparar("784-1024-10 p=4", w, info, ev, r)

    if torch.cuda.is_available():
        gpus = torch.cuda.device_count()
        print(f"\n=== [4] V3 en GPU ({torch.cuda.get_device_name(0)} x{gpus}), float64 ===")
        for p in range(1, gpus + 1):
            r = entrenar_v3(X_train, y_train, X_test, y_test, capas, workers=p, device="cuda",
                            seeds=[42], **base)["runs"][0]
            _comparar(f"V3 cuda p={p}", w42, info42, ev42, r)
    elif solo_gpu:
        raise SystemExit("--solo-gpu: PyTorch no ve ninguna GPU.")
    else:
        print("\n(Sin GPU visible: se omite el paso 4.)")

    print("\nV3 DA LOS MISMOS RESULTADOS QUE V1 EN TODAS LAS PRUEBAS.")


if __name__ == "__main__":
    main()
