"""
Verificación automática de equivalencia numérica y funcional V1 <-> V2
(Criterio 1 de Rúbrica: 25 puntos — "mismos resultados que V1").

Importa y ejecuta directamente el código oficial de V1 (`mlp_v1_secuencial.py`) y comprueba:
  1. Auto-pruebas de correctitud y verificación de 1 hilo BLAS de V1.
  2. Equivalencia bit a bit en `784 -> 128 -> 10`, `batch_size=128`, `lr=0.01`, `epocas=5`,
     `float64` (configuración exacta de V1) variando procesos p = 1, 2, 4, 6, 8, 12:
       - Pesos finales (rtol=1e-10, atol=1e-12)
       - Curva completa de pérdida por época (`loss_epocas`)
       - `test_loss` y `accuracy_pct` idénticos
  3. Equivalencia en las 5 semillas oficiales `SEMILLAS = (42, 43, 44, 45, 46)` con p = 6.
  4. Equivalencia al escalar el tamaño del problema (`oculta=1024, batch_size=512`) con p = 6.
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
):
    os.environ[_var] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"

import numpy as np
from threadpoolctl import threadpool_limits

import mlp_v1_secuencial as v1
from mlp_v2_shm import train_v2_shared_memory


def _flatten_v1_params(parametros) -> np.ndarray:
    W1, b1, W2, b2 = parametros
    return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])


def main() -> None:
    print("=== [Paso 1] Verificando pruebas internas y límite BLAS de V1 oficial ===")
    with threadpool_limits(limits=1):
        v1.comprobar_hilos()
        v1.verificar_correctitud()
    print("  V1 --self-test y BLAS (1 hilo): [OK]")

    print("\nCargando Fashion-MNIST (float64) mediante mlp_v1_secuencial.cargar_datos()...")
    X_train, y_train, X_test, y_test = v1.cargar_datos()

    # --- Paso 2: Equivalencia exacta en las 5 épocas completas (semilla 42, p=1..12) ---
    print(
        f"\n=== [Paso 2] V1 oficial vs V2 ({v1.ENTRADA}->{v1.OCULTA}->{v1.SALIDA}, "
        f"batch={v1.BATCH_SIZE}, épocas={v1.EPOCAS}, semilla=42, float64) ==="
    )
    with threadpool_limits(limits=1):
        p_v1, info_v1 = v1.entrenar(X_train, y_train, semilla=42, perfilado=False)
        ev_v1 = v1.evaluar(X_test, y_test, p_v1)
    w_v1 = _flatten_v1_params(p_v1)
    print(
        f"  V1 oficial | tiempo={info_v1['tiempo_s']:.4f}s | loss_final={info_v1['loss_final']:.6f} | "
        f"test_loss={ev_v1['test_loss']:.6f} | acc={ev_v1['accuracy_pct']:.2f}%"
    )

    for p in (1, 2, 4, 6, 8, 12):
        res_v2 = train_v2_shared_memory(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            layer_sizes=[v1.ENTRADA, v1.OCULTA, v1.SALIDA],
            num_workers=p,
            epochs=v1.EPOCAS,
            batch_size=v1.BATCH_SIZE,
            lr=v1.LEARNING_RATE,
            momentum=0.0,
            init_mode="normal001",
            seed=42,
            shuffle=False,
        )
        max_w = float(np.max(np.abs(w_v1 - res_v2["params"])))
        max_l = float(np.max(np.abs(np.array(info_v1["loss_epocas"]) - res_v2["epoch_losses"])))
        tl_diff = abs(ev_v1["test_loss"] - res_v2["test_loss"])
        acc_diff = abs(ev_v1["accuracy_pct"] - res_v2["test_accuracy"])

        np.testing.assert_allclose(w_v1, res_v2["params"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(info_v1["loss_epocas"], res_v2["epoch_losses"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(ev_v1["test_loss"], res_v2["test_loss"], rtol=1e-10, atol=1e-12)
        assert acc_diff == 0.0, f"Accuracy distinta para p={p}: {acc_diff}"

        r0 = res_v2["runs"][0]
        print(
            f"  V2 (p={p:2d})  | tiempo={r0['seconds']:.4f}s | loss_final={r0['final_loss']:.6f} | "
            f"acc={r0['test_accuracy']:.2f}% | max|ΔW|={max_w:.2e} | max|ΔL|={max_l:.2e} -> [OK]"
        )

    # --- Paso 3: Equivalencia en las 5 semillas oficiales SEMILLAS = (42..46) con p=6 ---
    print(f"\n=== [Paso 3] Verificando las 5 semillas oficiales {v1.SEMILLAS} (V1 vs V2 con p=6) ===")
    res_v2_5 = train_v2_shared_memory(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        layer_sizes=[v1.ENTRADA, v1.OCULTA, v1.SALIDA],
        num_workers=6,
        epochs=v1.EPOCAS,
        batch_size=v1.BATCH_SIZE,
        lr=v1.LEARNING_RATE,
        momentum=0.0,
        init_mode="normal001",
        seeds=v1.SEMILLAS,
        shuffle=False,
    )
    for idx, sem in enumerate(v1.SEMILLAS):
        with threadpool_limits(limits=1):
            p_v1_s, info_v1_s = v1.entrenar(X_train, y_train, semilla=sem, perfilado=False)
            ev_v1_s = v1.evaluar(X_test, y_test, p_v1_s)
        run_v2 = res_v2_5["runs"][idx]
        l_v2_curve = res_v2_5["all_epoch_losses"][idx]
        np.testing.assert_allclose(info_v1_s["loss_epocas"], l_v2_curve, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(ev_v1_s["test_loss"], run_v2["test_loss"], rtol=1e-10, atol=1e-12)
        assert ev_v1_s["accuracy_pct"] == run_v2["test_accuracy"]
        print(
            f"  Semilla {sem} | V1 acc={ev_v1_s['accuracy_pct']:.2f}% / loss={info_v1_s['loss_final']:.6f} | "
            f"V2(p=6) acc={run_v2['test_accuracy']:.2f}% / loss={run_v2['final_loss']:.6f} -> [OK]"
        )

    # --- Paso 4: Equivalencia al escalar tamaño del problema (784 -> 1024 -> 10, batch=512) ---
    print("\n=== [Paso 4] Equivalencia en tamaño escalado (784->1024->10, batch=512, 2 épocas, p=6) ===")
    with threadpool_limits(limits=1):
        p_v1_big, info_v1_big = v1.entrenar(
            X_train, y_train, semilla=42, perfilado=False, epocas=2, batch_size=512, oculta=1024
        )
        ev_v1_big = v1.evaluar(X_test, y_test, p_v1_big)
    res_v2_big = train_v2_shared_memory(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        layer_sizes=[v1.ENTRADA, 1024, v1.SALIDA],
        num_workers=6,
        epochs=2,
        batch_size=512,
        lr=v1.LEARNING_RATE,
        momentum=0.0,
        init_mode="normal001",
        seed=42,
        shuffle=False,
    )
    w_v1_big = _flatten_v1_params(p_v1_big)
    np.testing.assert_allclose(w_v1_big, res_v2_big["params"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(info_v1_big["loss_epocas"], res_v2_big["epoch_losses"], rtol=1e-10, atol=1e-12)
    assert ev_v1_big["accuracy_pct"] == res_v2_big["test_accuracy"]
    max_w_big = float(np.max(np.abs(w_v1_big - res_v2_big["params"])))
    print(
        f"  V1 (t={info_v1_big['tiempo_s']:.3f}s) vs V2 p=6 (t={res_v2_big['runs'][0]['seconds']:.3f}s) | "
        f"acc={ev_v1_big['accuracy_pct']:.2f}% | max|ΔW|={max_w_big:.2e} -> [OK]"
    )

    print("\nTODAS LAS VERIFICACIONES DE EQUIVALENCIA V1 <-> V2 PASARON CON ÉXITO.")


if __name__ == "__main__":
    main()
