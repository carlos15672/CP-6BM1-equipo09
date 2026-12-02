# Entrenamiento de una Red Neuronal Simple (MLP) con Paralelismo de Datos

Proyecto integrador para la materia de **Cómputo Paralelo** (Grupo 6BM1, Semestre 27/1 · ESCOM-IPN).
El objetivo es demostrar y medir la aceleración del entrenamiento de un Perceptrón Multicapa (MLP) sobre **Fashion-MNIST** mediante paralelismo de datos:
- **V1 — Secuencial oficial (`src/mlp_v1_secuencial.py`):** línea base perfilada en un solo hilo (`threadpool_limits(limits=1)` + `comprobar_hilos()`), 5 semillas `(42..46)` y auto-pruebas por diferencias centrales.
- **V2 — Memoria compartida (`src/mlp_v2_shm.py`):** paralelismo de datos en CPU con `multiprocessing`, `SharedMemory`, sincronización por barreras y *All-Reduce* paralelo alineado a caché de 64 bytes, validado bit a bit frente a V1.
- **V3 — Distribuida / GPU (`src/mlp_v3_ddp.py`):** PyTorch `DistributedDataParallel`, en CPU con backend *gloo* y en Kaggle con 2 GPUs T4 y backend *NCCL*; mismos resultados que V1 (ver [`docs/guia_v3_ddp.md`](docs/guia_v3_ddp.md)).

Integrantes y fichas técnicas de hardware: ver el [README principal](../README.md).

## Estructura del directorio `proyecto/`

```
proyecto/
├── Propuesta.md                   # H0: problema, datos, justificación y versiones V1–V3
├── Computo_secuencial_v1.py       # Borrador inicial de V1
├── docs/
│   ├── guia_v2_y_foster.md        # Diseño con Método de Foster y guía técnica para defensa oral
│   ├── guia_v3_ddp.md             # Diseño de V3 (DDP), por qué da lo mismo que V1 y cambios en vivo
│   └── borrador_reporte_final.md  # Borrador completo del reporte final con resultados oficiales V1 vs V2
├── src/
│   ├── dataset.py                 # Descarga y caché automática de Fashion-MNIST (IDX .gz, sin TensorFlow)
│   ├── mlp_v1_secuencial.py       # V1 oficial secuencial (perfilado 8 etapas + self-test + 5 semillas)
│   ├── mlp_core.py                # Núcleo matemático del MLP alineado bit a bit con V1
│   ├── mlp_v2_shm.py              # V2: Paralelismo de datos en memoria compartida
│   ├── verificar_v1_v2.py         # Verificación automática de equivalencia numérica V1 <-> V2
│   ├── benchmark_v1_vs_v2.py      # Batería experimental oficial V1 vs V2 (5 semillas 42..46)
│   ├── perfilado_mlp.py           # Perfilado adicional por etapas en arquitecturas float32/float64
│   ├── mlp_v3_ddp.py              # V3: PyTorch DDP (gloo en CPU, NCCL en GPU)
│   ├── verificar_v1_v3.py         # Verificación V1 <-> V3 (pesos, pérdidas y exactitud)
│   └── benchmark_v3.py            # Batería V1 vs V3 (5 semillas, 3 tamaños, con y sin comunicación)
├── scripts/
│   ├── plot_v1_vs_v2.py           # Tablas y gráficas oficiales V1 vs V2 (Amdahl, Gustafson, Karp-Flatt, Roofline FP64)
│   ├── run_v2.sh                  # Batería complementaria en float32 (arquitectura 2 capas de Propuesta.md)
│   ├── plot_v2.py                 # Gráficas complementarias float32
│   ├── roofline_v2.py             # Modelo Roofline complementario float32
│   └── plot_v3.py                 # Tablas y gráficas de V3 (speedup, eficiencia, leyes, GPU)
├── notebooks/
│   └── v3_kaggle_ddp.ipynb        # V3 en Kaggle con 2 x Tesla T4 (NCCL)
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

## Instrucciones de Ejecución (V3, PyTorch DDP)

V3 necesita además PyTorch. Versiones con las que se probó en CPU:

| Dependencia | Versión probada |
|---|---|
| Python | `3.12.8` (Windows 11) |
| PyTorch | `2.15.0+cpu` |
| NumPy | `2.5.5` |

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # en Kaggle ya viene instalado con CUDA
```

### 1. Verificar que V3 da los mismos resultados que V1
```bash
cd proyecto/src
python3 verificar_v1_v3.py
```

### 2. Una corrida de V3
```bash
python3 mlp_v3_ddp.py --preset v1_base -p 4 --seeds 42,43,44,45,46 --warmup   # CPU, gloo
python3 mlp_v3_ddp.py --preset v1_base --device cuda -p 2                      # 2 GPUs, NCCL
```

### 3. Batería V1 vs V3 y gráficas
```bash
python3 benchmark_v3.py --device cpu      # results/v3_cpu_tiempos.csv
cd ..
python3 scripts/plot_v3.py                # resumen_v3.csv y gráficas v3_*.png
```
La parte de GPU se corre en Kaggle con `notebooks/v3_kaggle_ddp.ipynb` (GPU T4 x2); los CSV que descarga (`v3_cuda_tiempos.csv`, `v3_cuda_fp32_tiempos.csv`) se copian a `results/` y se vuelve a correr `plot_v3.py`.
