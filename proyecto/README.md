# Entrenamiento de una Red Neuronal Simple (MLP) con Paralelismo de Datos

Proyecto integrador para la materia de **Cómputo Paralelo** (Grupo 6BM1, Semestre 27/1 · ESCOM-IPN).
El objetivo es demostrar y medir la aceleración del entrenamiento de un Perceptrón Multicapa (MLP) sobre **Fashion-MNIST** mediante paralelismo de datos:
- **V1 — Secuencial oficial (`src/mlp_v1_secuencial.py`):** línea base perfilada en un solo hilo (`threadpool_limits(limits=1)` + `comprobar_hilos()`), 5 semillas `(42..46)` y auto-pruebas por diferencias centrales.
- **V2 — Memoria compartida (`src/mlp_v2_shm.py`):** paralelismo de datos en CPU con `multiprocessing`, `SharedMemory`, sincronización por barreras y *All-Reduce* paralelo alineado a caché de 64 bytes, validado bit a bit frente a V1.
- **V3 — Distribuida / GPU:** PyTorch DDP.

Integrantes y fichas técnicas de hardware: ver el [README principal](../README.md).

## Estructura del directorio `proyecto/`

```
proyecto/
├── Propuesta.md                   # H0: problema, datos, justificación y versiones V1–V3
├── Computo_secuencial_v1.py       # Borrador inicial de V1
├── docs/
│   ├── guia_v2_y_foster.md        # Diseño con Método de Foster y guía técnica para defensa oral
│   └── borrador_reporte_final.md  # Borrador completo del reporte final con resultados oficiales V1 vs V2
├── src/
│   ├── dataset.py                 # Descarga y caché automática de Fashion-MNIST (IDX .gz, sin TensorFlow)
│   ├── mlp_v1_secuencial.py       # V1 oficial secuencial (perfilado 8 etapas + self-test + 5 semillas)
│   ├── mlp_core.py                # Núcleo matemático del MLP alineado bit a bit con V1
│   ├── mlp_v2_shm.py              # V2: Paralelismo de datos en memoria compartida
│   ├── verificar_v1_v2.py         # Verificación automática de equivalencia numérica V1 <-> V2
│   ├── benchmark_v1_vs_v2.py      # Batería experimental oficial V1 vs V2 (5 semillas 42..46)
│   └── perfilado_mlp.py           # Perfilado adicional por etapas en arquitecturas float32/float64
├── scripts/
│   ├── plot_v1_vs_v2.py           # Tablas y gráficas oficiales V1 vs V2 (Amdahl, Gustafson, Karp-Flatt, Roofline FP64)
│   ├── run_v2.sh                  # Batería complementaria en float32 (arquitectura 2 capas de Propuesta.md)
│   ├── plot_v2.py                 # Gráficas complementarias float32
│   └── roofline_v2.py             # Modelo Roofline complementario float32
└── results/                       # Archivos CSV y figuras PNG oficiales generadas
```

## Requisitos Técnicos y Dependencias

Para V1 y V2 en local / WSL2 (entorno `cp-env` de la Práctica 1, compatible con Python ≥ 3.10):

| Dependencia | Versión probada (`cp-env` WSL2) |
|---|---|
| Python | `3.14.4` (también probado en `3.12.3`) |
| NumPy / BLAS | `numpy==2.5.3` (`OpenBLAS 0.3.34`) |
| Pandas | `pandas==3.0.6` |
| Matplotlib | `matplotlib==3.11.2` |
| Threadpoolctl | `threadpoolctl==3.8.0` |

```bash
source ~/cp-env/bin/activate
pip install numpy==2.5.3 pandas==3.0.6 matplotlib==3.11.2 threadpoolctl==3.8.0
```

## Instrucciones de Ejecución (V1 oficial y V2)

### 1. Auto-pruebas de V1 y verificación automática de equivalencia V1 ↔ V2
```bash
cd proyecto/src
python3 mlp_v1_secuencial.py --self-test
python3 verificar_v1_v2.py
```

### 2. Ejecutar entrenamiento individual de V2 con la configuración exacta de V1
```bash
cd proyecto/src
python3 mlp_v2_shm.py --preset v1_base --workers 4 --seeds 42,43,44,45,46 --warmup
```

### 3. Reproducir toda la batería oficial V1 vs V2 (5 semillas) y generar gráficas + Roofline
```bash
cd proyecto/src
python3 benchmark_v1_vs_v2.py

cd ..
python3 scripts/plot_v1_vs_v2.py
```
Genera en `proyecto/results/`: `v1_perfilado_oficial.csv`, `v1_perfilado_oficial.png`, `v1_vs_v2_tiempos.csv`, `resumen_v1_vs_v2.csv`, `roofline_v1_vs_v2.csv`, `v1_vs_v2_speedup_eficiencia.png`, `v1_vs_v2_leyes_y_desglose.png` y `v1_vs_v2_roofline.png`.
