#!/usr/bin/env bash
# Ejecutar desde proyecto/src:
#   bash ../scripts/run_v2.sh
#
# Variables opcionales de entorno:
#   REPS=5 EPOCHS=3 WORKERS="1 2 4 6 8 12" PRESETS="chico mediano propuesta" bash ../scripts/run_v2.sh

set -euo pipefail

mkdir -p ../results

REPS="${REPS:-5}"
EPOCHS="${EPOCHS:-2}"
N_SAMPLES="${N_SAMPLES:-60000}"
WORKERS="${WORKERS:-1 2 4 6 8 12}"
PRESETS="${PRESETS:-chico mediano propuesta}"

OUT_CSV="../results/v2_tiempos.csv"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "variant,preset,arch,n_samples,batch_size,epochs,workers,rep,seed,seconds,compute_s,sync_s,throughput_img_s,gflops,cpu_over_wall,final_loss,test_accuracy,test_loss" > "$OUT_CSV"

for preset in $PRESETS; do
  echo "============================================================"
  echo " Evaluando tamaño de problema: $preset (épocas=$EPOCHS, reps=$REPS)"
  echo "============================================================"

  # ------------------------------------------------------------------
  # LÍNEA BASE SECUENCIAL (T_1):
  # Cuando tu compañero entregue el script definitivo de V1 con los
  # mismos hiperparámetros y formato CSV, puedes sustituir esta línea
  # por la llamada directa a V1 manteniendo variant="v1_base".
  # ------------------------------------------------------------------
  echo "  -> Línea base secuencial (p=1)..."
  python3 mlp_v2_shm.py \
    --preset "$preset" \
    --epochs "$EPOCHS" \
    --n-samples "$N_SAMPLES" \
    --workers 1 \
    --reps "$REPS" \
    --warmup \
    --variant "v1_base" \
    --csv >> "$OUT_CSV"

  # ------------------------------------------------------------------
  # V2 MEMORIA COMPARTIDA variando número de procesos / hilos (p > 1)
  # ------------------------------------------------------------------
  for p in $WORKERS; do
    if [ "$p" -eq 1 ]; then
      continue
    fi
    echo "  -> V2 Memoria Compartida con p=$p procesos..."
    python3 mlp_v2_shm.py \
      --preset "$preset" \
      --epochs "$EPOCHS" \
      --n-samples "$N_SAMPLES" \
      --workers "$p" \
      --reps "$REPS" \
      --warmup \
      --variant "v2_shm" \
      --csv >> "$OUT_CSV"
  done
done

echo ""
echo "Mediciones guardadas en $OUT_CSV"
echo "Para generar tablas y gráficas ejecuta desde proyecto/:"
echo "  python3 scripts/plot_v2.py"
