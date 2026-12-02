# Borrador Estructurado del Reporte Final — Proyecto Integrador (6BM1 · 27/1)

**Título:** Entrenamiento de una Red Neuronal Simple (MLP) sobre Fashion-MNIST con Paralelismo de Datos  
**Materia:** Cómputo Paralelo · Grupo 6BM1 · Semestre 27/1 · ESCOM-IPN  
**Integrantes:** Arce Padilla Carlos (2024630998) · Montes Olguin José Alberto (2024631047) · Salinas Padilla Rubén Iván (2024630873)

---

## 1. Introducción y Definición del Problema

El entrenamiento de modelos de aprendizaje profundo constituye una de las cargas computacionales más intensivas en la inteligencia artificial moderna. Aun en una arquitectura clásica como el Perceptrón Multicapa (*Multilayer Perceptron*, MLP), el ajuste iterativo de los pesos mediante descenso de gradiente por mini-lotes (*mini-batch SGD*) ejecuta cientos de multiplicaciones matriciales densas por época.

En este proyecto se aborda la clasificación multiclase sobre el conjunto de datos **Fashion-MNIST** ($N = 60{,}000$ imágenes de entrenamiento y $10{,}000$ de prueba de $28 \times 28$ píxeles en escala de grises, vectorizadas a $784$ entradas y $10$ categorías). Dado un mini-lote $\mathcal{B} = \{(x_i, y_i)\}_{i=1}^{B}$ y parámetros $\theta = (W_1, b_1, W_2, b_2)$, la función de pérdida de entropía cruzada (formulada de manera numéricamente estable mediante LogSumExp) y su gradiente son:

$$L_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i=1}^{B} \left(\log\sum_{c=1}^{10} e^{z_{i,c}} - z_{i,y_i}\right), \qquad \nabla_{\theta} L_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i=1}^{B} \nabla_{\theta} \ell_i(\theta)$$

Aunque la evolución entre pasos $t \to t+1$ es estrictamente secuencial ($\theta_{t+1} = \theta_t - \eta \nabla L_{\mathcal{B}_t}(\theta_t)$), los $B$ términos de gradiente dentro de un mismo mini-lote son independientes entre sí. Esto permite aplicar **paralelismo de datos**, comparando tres implementaciones del mismo algoritmo: **V1** secuencial perfilada, **V2** en memoria compartida multinúcleo y **V3** distribuida / GPU.

---

## 2. Perfilado Oficial de V1 y Diseño con el Método de Foster

### 2.1 Perfilado de la línea base secuencial (`mlp_v1_secuencial.py`)
Ejecutando la versión oficial **V1** (`784 → 128 → 10`, `batch_size = 128`, `lr = 0.01`, `5` épocas, `float64`, `SEMILLAS = (42, 43, 44, 45, 46)`, BLAS verificado estrictamente a 1 hilo mediante `threadpoolctl`) sobre el Intel Core i5-12400F en WSL2 (`results/v1_perfilado_oficial.csv`):

| Etapa medida en V1 | Tiempo promedio ± DE [s] | Porcentaje ± DE [%] | ¿Paralelizable por lote? |
|---|---:|---:|---|
| `backward_oculta` ($dW_1, db_1$) | 1.451 ± 0.036 | **41.91 ± 0.23%** | Sí (datos independientes) |
| `forward_oculta` ($X W_1 + b_1$, ReLU) | 1.412 ± 0.033 | **40.75 ± 0.33%** | Sí (datos independientes) |
| `actualizacion` (SGD sobre $W_1,b_1,W_2,b_2$) | 0.285 ± 0.017 | **8.23 ± 0.27%** | Por bloques de parámetros |
| `forward_salida_softmax` | 0.148 ± 0.007 | 4.26 ± 0.09% | Sí |
| `backward_salida` ($dW_2, db_2$) | 0.086 ± 0.005 | 2.49 ± 0.07% | Sí |
| `perdida` (LogSumExp) | 0.072 ± 0.006 | 2.07 ± 0.10% | Sí (reducción escalar) |
| `otros` (bucle/control) | 0.005 ± 0.000 | 0.15 ± 0.01% | No (serial) |
| `seleccion_lote` | 0.005 ± 0.000 | 0.15 ± 0.01% | Sí (índices disjuntos) |

*(Insertar figura `results/v1_perfilado_oficial.png`)*

Las dos capas densas de mayor dimensión (`forward_oculta` + `backward_oculta`) concentran **82.66%** del tiempo total, y el cómputo de gradientes por muestra supera el **91.4%** del tiempo de entrenamiento.

### 2.2 Diseño paralelo (Metodología PCAM de Ian Foster)
1. **Particionamiento:** Se descompone el mini-lote $\mathcal{B}$ a lo largo del eje de muestras en $p$ sub-lotes disjuntos (*shards*) de tamaño $B_r \in \{\lfloor B/p \rfloor, \lceil B/p \rceil\}$. Adicionalmente, el vector plano de parámetros $\theta \in \mathbb{R}^{P}$ se particiona en $p$ bloques disjuntos durante el paso de reducción y actualización SGD.
2. **Comunicación:** En **V2** (memoria compartida), $X_{\text{train}}$, $y_{\text{train}}$ y el vector de parámetros $\theta$ residen en segmentos POSIX `SharedMemory` (cero copias y cero serialización `pickle`). Cada proceso $r$ escribe sus gradientes ponderados por $1/B$ en su fila `grads_2d[r, :]`. Tras una primera barrera (`Barrier`), cada proceso ejecuta una reducción por bloques (*All-Reduce* en memoria compartida) sumando las $p$ filas sobre su segmento exclusivo `[p_start, p_end)` y aplicando la actualización SGD *in-place*. Una segunda barrera sincroniza el inicio del siguiente mini-lote.
3. **Aglomeración:** Las muestras se agrupan en sub-lotes matriciales para aprovechar BLAS Nivel 3 (`GEMM`); se emplean trabajadores persistentes (patrón **SPMD**) durante todas las épocas para amortizar la creación de procesos; las filas de `grads_2d` y los bloques `[p_start, p_end)` se alinean a múltiplos exactos de **64 bytes** (1 línea de caché x86-64) para eliminar *false sharing* en el protocolo MESI.
4. **Mapeo:** Se mapea un proceso trabajador por núcleo físico/lógico ($p \in \{2, 4, 6, 8, 12\}$), con el proceso coordinador participando como `rank = 0` y forzando 1 hilo interno de BLAS por proceso (`OMP/OPENBLAS/MKL/BLIS_NUM_THREADS=1` + `threadpool_limits(limits=1)`).

---

## 3. Implementaciones (V1, V2 y V3)

### 3.1 V1 — Secuencial (`src/mlp_v1_secuencial.py`)
Implementación secuencial de referencia en NumPy (`float64`, `784 → 128 → 10`, `batch_size = 128`, `lr = 0.01`, `5` épocas, `SEMILLAS = (42, 43, 44, 45, 46)`). Incluye pruebas unitarias de gradientes por diferencias centrales (`--self-test`), verificación de aditividad de gradientes por sub-lotes, comprobación estricta de un solo hilo BLAS (`comprobar_hilos()`) y perfilado instrumentado en 8 etapas.

### 3.2 V2 — Memoria Compartida (`src/mlp_v2_shm.py` + `src/mlp_core.py`)
Implementación de paralelismo de datos síncrono con `multiprocessing`, `SharedMemory` y `Barrier`. Para garantizar equivalencia exacta incluso cuando $B$ no es múltiplo de $p$ (ej. $B = 128, p = 6$), cada proceso divide `dz2` entre el tamaño **global** del lote (`actual_b`) antes de sumar los $p$ gradientes parciales.

**Validación de corrección (`src/verificar_v1_v2.py`):** Comparando directamente contra `mlp_v1_secuencial.entrenar()` en las 5 épocas completas y las 5 semillas oficiales (`42..46`) para $p \in \{1, 2, 4, 6, 8, 12\}$:
- Error máximo en pesos finales: $|\Delta W|_{\max} \le 6.11 \times 10^{-16}$ (épsilon de máquina `float64`).
- Error máximo en la curva de pérdida por época: $|\Delta L|_{\max} \le 1.11 \times 10^{-15}$.
- Exactitud en prueba: **100% idéntica** en las 5 semillas (`75.91%`, `76.18%`, `75.96%`, `75.97%`, `76.24%`; promedio `76.052%`).

### 3.3 V3 — PyTorch DistributedDataParallel (`src/mlp_v3_ddp.py`)
Misma red, mismos datos, mismo orden de lotes y mismas semillas que V1, pero el paralelismo de datos lo hace `torch.distributed`: `p` procesos con una réplica del modelo cada uno, el mini-lote repartido en sub-lotes contiguos (mismo reparto que V2) y los gradientes sincronizados con *all-reduce* por DDP. En CPU se usa el backend **gloo** (1 hilo por proceso) y en GPU el backend **NCCL** (Kaggle, 2 × Tesla T4). DDP promedia los gradientes por defecto; como cada proceso ya divide su pérdida entre el $B$ global, se registra un *hook* (`allreduce_suma`) que los **suma**, igual que el All-Reduce de V2. Detalle del diseño en `docs/guia_v3_ddp.md`.

**Validación de corrección (`src/verificar_v1_v3.py`):** contra `mlp_v1_secuencial.entrenar()` en `float64`, con $p \in \{1, 2, 4, 6, 8\}$, las 5 semillas oficiales y el tamaño `784-1024-10`:
- Error máximo en pesos finales: $|\Delta W|_{\max} \le 6.1 \times 10^{-16}$; en la curva de pérdida: $|\Delta L|_{\max} \le 1.1 \times 10^{-15}$.
- Exactitud en prueba idéntica en las 5 semillas (`75.91%`, `76.18%`, `75.96%`, `75.97%`, `76.24%`).
- No es igualdad bit a bit porque PyTorch usa MKL (y cuBLAS en GPU) en lugar de OpenBLAS, y el orden de las sumas cambia; la diferencia queda en el épsilon de máquina.

**Resultados en CPU (gloo), AMD Ryzen 9 5900HS (8 núcleos / 16 hilos), Windows 11, PyTorch 2.15.0, 5 semillas (`results/v3_cpu_tiempos.csv`, `results/resumen_v3.csv`).** V1 se midió en la misma máquina. "Sin comunicación" es la misma corrida con `ddp.no_sync()` (sin all-reduce; solo sirve para medir el cómputo):

| Tamaño | V1 [s] | V3 $p=1$ [s] | Mejor V3 [s] ($p$) | Speedup | V3 sin comunicación, mismo $p$ [s] | % comunicación |
|---|---:|---:|---:|---:|---:|---:|
| `v1_base` (784-128-10, $B=128$) | 2.818 ± 0.043 | 5.165 ± 0.053 | 9.520 ± 0.126 (4) | 0.30× | 3.37 | 64.6% |
| `v1_512` (784-512-10, $B=512$) | 7.000 ± 0.071 | 8.173 ± 0.104 | 7.420 ± 0.069 (4) | 0.94× | 3.76 | 49.3% |
| `v1_2048` (784-2048-10, $B=512$) | 19.707 ± 0.095 | 18.343 ± 0.089 | 22.850 ± 0.237 (4) | 0.86× | 10.28 | 55.0% |

*(Insertar figuras `results/v3_cpu_speedup_eficiencia.png`, `results/v3_cpu_leyes_y_desglose.png` y `results/v2_vs_v3_speedup.png`)*

En CPU, V3 **no** acelera a V1: el cómputo sí escala (sin all-reduce, `v1_2048` baja a 10.3 s con $p=4$, $1.92\times$), pero gloo manda los gradientes por *sockets* TCP aunque los procesos estén en la misma máquina, y cada paso pierde ≈ 2.6–3.8 ms en el all-reduce de los 0.8 MB de `v1_base` y ≈ 53–64 ms en el de los 13 MB de `v1_2048`. Eso es entre 49% y 73% del tiempo con $p \ge 2$, y la métrica de Karp-Flatt da $e(p) > 1$ en todos los casos. La comparación con V2 lo deja claro: con la misma partición de datos, V2 llega a $2.08\times$ porque su all-reduce es una suma directa en memoria compartida. En $p = 1$ hay además un costo fijo de PyTorch (despacho de operaciones y autograd) que pesa en el modelo chico (`v1_base`: 5.2 s contra 2.8 s de V1) y desaparece en el grande (`v1_2048`: 18.3 s contra 19.7 s).

**Resultados en GPU (NCCL), Kaggle 2 × Tesla T4 (PCIe, sin NVLink), 5 semillas (`results/v3_cuda_tiempos.csv`, `results/v3_cuda_fp32_tiempos.csv`, `results/resumen_v3.csv`).** V1 se volvió a medir en el CPU de Kaggle (1 hilo), así que el speedup compara contra V1 en esa misma máquina. En `float64` la verificación en GPU da los mismos resultados que V1 con 1 y 2 GPUs ($|\Delta W|_{\max} = 4.4 \times 10^{-16}$, misma exactitud), y el benchmark comprueba la pérdida y la exactitud de las 5 semillas en cada punto. En `float32` ya no es igual bit a bit, pero la exactitud en prueba salió idéntica a la de V1 en las 15 corridas por variante.

| Tamaño | V1 CPU [s] | V3 1 GPU fp64 [s] | V3 2 GPU fp64 [s] | Escalamiento 1→2 GPU (fp64) | V3 1 GPU fp32 [s] | V3 2 GPU fp32 [s] |
|---|---:|---:|---:|---:|---:|---:|
| `v1_base` | 4.507 ± 0.043 | 4.054 ± 0.060 (1.11×) | 4.648 ± 0.042 (0.97×) | 0.87× | 4.008 ± 0.068 (1.13×) | 4.565 ± 0.039 (0.99×) |
| `v1_512` | 7.478 ± 0.021 | 1.667 ± 0.003 (4.49×) | 1.178 ± 0.003 (6.35×) | 1.42× ($e = 0.41$) | 0.614 ± 0.015 (12.17×) | 0.694 ± 0.022 (10.76×) |
| `v1_2048` | 18.592 ± 0.103 | 4.237 ± 0.012 (4.39×) | 2.944 ± 0.005 (6.32×) | 1.44× ($e = 0.39$) | 0.406 ± 0.004 (45.28×) | 0.532 ± 0.001 (34.60×) |

*(Entre paréntesis: speedup contra V1. Escalamiento = $T_{1\,\text{GPU}} / T_{2\,\text{GPU}}$ de V3; $e$ = Karp-Flatt calculada contra V3 con 1 GPU. Insertar figura `results/v3_gpu.png`)*

- **La GPU sí acelera cuando el modelo es suficientemente grande.** Con 1 T4, `v1_512` y `v1_2048` van 4.4–4.5× más rápido que V1 en `float64` y 12–45× en `float32`. La T4 hace FP64 a 1/32 de su velocidad en FP32, por eso la diferencia tan grande entre precisiones.
- **En `float64`, pasar de 1 a 2 GPUs escala 1.42–1.44×** (eficiencia ≈ 71–72%, Karp-Flatt $e \approx 0.4$). El cómputo se reduce casi a la mitad (sin all-reduce, `v1_2048` pasa de 4.17 s a 2.19 s), y lo que se pierde es el all-reduce por PCIe: ≈ 3.2 ms por paso para los 13 MB de gradientes de `v1_2048` (≈ 26% del tiempo) y ≈ 0.9 ms para los 3.3 MB de `v1_512`.
- **En `float32`, 2 GPUs son más lentas que 1** (0.76–0.88×). El cómputo por paso ya es tan corto (≈ 1.4 ms en `v1_2048`) que no se reduce al partir el lote: cada GPU recibe solo 256 imágenes y el tiempo lo dominan el lanzamiento de kernels y el all-reduce, que ahora pesa más que el cómputo que se ahorra. Es el caso que predice Amdahl cuando la fracción de comunicación crece al acelerar la parte paralela.
- **En `v1_base` la GPU casi no ayuda** (1.1×). Con 128 neuronas y lotes de 128 imágenes, cada operación es demasiado chica para ocupar la GPU, y el tiempo se va en el costo fijo de cada paso (Python, despacho de PyTorch y lanzamiento de kernels). Con 2 GPUs además se agrega el all-reduce, así que empeora.

**Conclusión de V3:** DDP da los mismos resultados que V1 en CPU y en GPU. En una sola CPU no conviene (gloo comunica por TCP y V2 con memoria compartida es mejor), pero en GPU es la versión más rápida del proyecto: hasta 6.3× en `float64` con 2 GPUs y 45× en `float32` con 1 GPU. Agregar una segunda GPU solo ayuda cuando el cómputo por paso es mayor que el costo del all-reduce, como en `float64` con los modelos grandes.

---

## 4. Metodología Experimental

- **Hardware medido:** 12th Gen Intel Core i5-12400F (6 núcleos físicos / 12 hilos lógicos SMT, base 2.50 GHz / turbo hasta 4.40 GHz, L1d 48 KiB/núcleo, L2 1.25 MiB/núcleo, L3 compartida 18 MiB, AVX2 + FMA, 7.7 GiB RAM en Ubuntu WSL2). Software: Python 3.14.4, NumPy 2.5.3 (OpenBLAS 0.3.34), `threadpoolctl 3.8.0`.
- **Protocolo (`src/benchmark_v1_vs_v2.py`):** Cada punto se ejecuta con calentamiento descartado (`semilla = 0`) seguido de **5 repeticiones** usando las 5 semillas oficiales `(42, 43, 44, 45, 46)`, verificando `CPU/Wall = 1.00` en V1 y equivalencia exacta en las 5 semillas para cada `p`.
- **Variación del tamaño del problema (mismo modelo V1 `784 → oculta → 10`, `float64`, `lr = 0.01`):**
  1. `v1_base`: `784 → 128 → 10`, `batch = 128`, 5 épocas ($101{,}770$ parámetros $\approx 0.81\text{ MB}$).
  2. `v1_512`: `784 → 512 → 10`, `batch = 512`, 3 épocas ($407{,}050$ parámetros $\approx 3.26\text{ MB}$).
  3. `v1_2048`: `784 → 2048 → 10`, `batch = 512`, 2 épocas ($1{,}628{,}170$ parámetros $\approx 13.03\text{ MB}$).

---

## 5. Resultados Oficiales V1 vs V2 (5 semillas: 42..46, `float64`)

Datos completos en `results/v1_vs_v2_tiempos.csv` y `results/resumen_v1_vs_v2.csv`:

| Tamaño | Arquitectura | $p$ | Tiempo $T \pm \sigma$ [s] | Speedup $S(p)$ | Eficiencia $E(p)$ | Karp-Flatt $e(p)$ | % Sync | GFLOPS (FP64) | `CPU/Wall` | Test Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_base` | `784-128-10` ($B=128$) | V1 (1) | 3.358 ± 0.035 | 1.00× | 1.000 | — | 0.0% | 36.55 | 1.00 | 76.05% |
| `v1_base` | `784-128-10` ($B=128$) | 2 | **2.567 ± 0.069** | **1.31×** | 0.654 | 0.529 | 30.8% | **47.84** | 1.73 | 76.05% |
| `v1_base` | `784-128-10` ($B=128$) | 4 | 2.869 ± 0.377 | 1.17× | 0.293 | 0.806 | 52.2% | 43.40 | 2.66 | 76.05% |
| `v1_base` | `784-128-10` ($B=128$) | 6 | 2.784 ± 0.108 | 1.21× | 0.201 | 0.795 | 60.7% | 44.13 | 3.35 | 76.05% |
| `v1_base` | `784-128-10` ($B=128$) | 8 | 4.322 ± 0.486 | 0.78× | 0.097 | 1.328 | 72.1% | 28.68 | 3.49 | 76.05% |
| `v1_base` | `784-128-10` ($B=128$) | 12 | 7.339 ± 1.306 | 0.46× | 0.038 | 2.293 | 81.7% | 17.15 | 3.83 | 76.05% |
| `v1_512` | `784-512-10` ($B=512$) | V1 (1) | 7.516 ± 0.512 | 1.00× | 1.000 | — | 0.0% | 39.33 | 1.00 | 62.51% |
| `v1_512` | `784-512-10` ($B=512$) | 2 | 5.256 ± 0.283 | 1.43× | 0.715 | 0.399 | 16.6% | 56.17 | 1.87 | 62.51% |
| `v1_512` | `784-512-10` ($B=512$) | 4 | 4.087 ± 0.378 | 1.84× | 0.460 | 0.392 | 28.4% | 72.54 | 3.34 | 62.51% |
| `v1_512` | `784-512-10` ($B=512$) | 6 | **3.625 ± 0.192** | **2.07×** | 0.346 | 0.379 | 34.4% | **81.42** | 4.66 | 62.51% |
| `v1_512` | `784-512-10` ($B=512$) | 8 | 4.130 ± 0.444 | 1.82× | 0.228 | 0.485 | 43.9% | 71.97 | 5.41 | 62.51% |
| `v1_512` | `784-512-10` ($B=512$) | 12 | 4.580 ± 0.184 | 1.64× | 0.137 | 0.574 | 51.1% | 64.40 | 7.02 | 62.51% |
| `v1_2048` | `784-2048-10` ($B=512$) | V1 (1) | 17.975 ± 0.243 | 1.00× | 1.000 | — | 0.0% | 43.70 | 1.00 | 65.13% |
| `v1_2048` | `784-2048-10` ($B=512$) | 2 | 11.141 ± 0.137 | 1.61× | 0.807 | 0.240 | 14.5% | 70.51 | 1.94 | 65.13% |
| `v1_2048` | `784-2048-10` ($B=512$) | 4 | **8.639 ± 0.194** | **2.08×** | 0.520 | 0.308 | 25.0% | **90.95** | 3.65 | 65.13% |
| `v1_2048` | `784-2048-10` ($B=512$) | 6 | 9.989 ± 0.405 | 1.80× | 0.300 | 0.467 | 30.2% | 78.74 | 5.18 | 65.13% |
| `v1_2048` | `784-2048-10` ($B=512$) | 8 | 9.837 ± 0.375 | 1.83× | 0.228 | 0.483 | 33.1% | 79.94 | 6.59 | 65.13% |
| `v1_2048` | `784-2048-10` ($B=512$) | 12 | 11.626 ± 0.241 | 1.55× | 0.129 | 0.615 | 35.8% | 67.58 | 9.08 | 65.13% |

*(Insertar figuras `results/v1_vs_v2_speedup_eficiencia.png` y `results/v1_vs_v2_leyes_y_desglose.png`)*

---

## 6. Análisis con Leyes de Rendimiento y Modelo Roofline (FP64)

### 6.1 Ley de Amdahl, Gustafson-Barsis y Granularidad del Problema
- En **`v1_base`** (`784-128-10`, $B=128$), cada mini-lote ejecuta únicamente $\sim 25\text{ MFLOP}$ y tarda $\sim 1.4\text{ ms}$ en 1 hilo, realizándose **2,345 sincronizaciones de lote** en 5 épocas (4,690 barreras POSIX). Al repartir $128$ imágenes entre $p = 6$ o $p = 12$ procesos, cada trabajador procesa apenas $21$ o $10$ imágenes entre barreras, haciendo que el tiempo de sincronización pase del $30.8\%$ ($p=2$) al **$81.7\%$** ($p=12$). La fracción serial efectiva de Amdahl resulta $f = 0.71$ ($S_{\max} = 1.41\times$), confirmando experimentalmente lo advertido en nuestra Propuesta H0.
- Al incrementar el tamaño del problema (**`v1_512`** y **`v1_2048`** con $B = 512$), las barreras por época se reducen $4\times$ y el trabajo matricial por paso crece $16\times$–$64\times$. La fracción serial de Amdahl cae a **$f = 0.39$** ($S_{\max} = 2.57\times$) en `v1_512` y **$f = 0.34$** ($S_{\max} = 2.96\times$) en `v1_2048`, elevando el *speedup* medido hasta **$2.07\times$–$2.08\times$** y el *speedup* escalado de **Gustafson-Barsis** hasta **$4.5\times$ en $p=6$ y $8.1\times$ en $p=12$**.

### 6.2 Métrica de Karp-Flatt $e(p)$ y Caché L3 (18 MiB)
- En **`v1_base`**, $e(p)$ supera incluso $1.0$ para $p \ge 8$ ($e(8) = 1.33$, $e(12) = 2.29$), indicador clásico de **desaceleración paralela** (*slowdown*) donde la sobrecarga de comunicación y planificación supera el cómputo ahorrado.
- En **`v1_512`** ($3.26\text{ MB}$ por fila de gradientes; $19.5\text{ MB}$ en $p=6$, cercano a los **18 MiB de L3**), $e(p)$ permanece casi constante sobre los núcleos físicos ($0.399 \to 0.392 \to 0.379$), logrando su máximo en $p = 6$ ($2.07\times$) antes de degradarse en SMT ($p = 8, 12$).
- En **`v1_2048`** (`float64`, 8 bytes/elemento), cada fila de gradientes pesa **$13.03\text{ MB}$**: con $p = 4$ (`grads_2d` = $52\text{ MB}$) alcanza **$2.08\times$** ($91.0\text{ GFLOPS}$), mientras que con $p = 6$ (`grads_2d` = $78\text{ MB} > 4.3\times\text{ L3}$) el tráfico DRAM provoca un salto en $e(p)$ de $0.308 \to 0.467$.

### 6.3 Modelo Roofline FP64 (Puntos Extra)
Mediante `scripts/plot_v1_vs_v2.py` se midió el ancho de banda DRAM en `float64` (STREAM Triad 192 MB): $\beta_1 = 7.48\text{ GB/s}$ (1 núcleo) y $\beta_6 = 15.41\text{ GB/s}$ (6 núcleos), frente a los picos teóricos AVX2+2×FMA en doble precisión ($16\text{ DP FLOP/ciclo/núcleo}$): $\Pi_1 = 70.4\text{ GFLOPS}$ (4.4 GHz) y $\Pi_6 = 384.0\text{ GFLOPS}$ (4.0 GHz all-core), con punto de cresta $I^*_6 = 24.9\text{ FLOP/Byte}$.

*(Insertar figura `results/v1_vs_v2_roofline.png`)*

- En $p = 1$, `v1_512` y `v1_2048` alcanzan $39.3\text{–}43.7\text{ GFLOPS}$ FP64 ($\approx 56\text{–}62\%$ del pico de un núcleo) en la región **Compute-Bound** ($I > I^*$).
- Al paralelizar a $p = 6$, la reducción del sub-lote $B/p$ desplaza la intensidad aritmética hacia la izquierda del punto de cresta ($I^* = 24.9\text{ FLOP/B}$): **`v1_base V2(p=6)` choca prácticamente contra el techo inclinado de DRAM** ($44.1\text{ GFLOPS}$ en $I = 3.1\text{ FLOP/B}$ frente a un techo de $47.7\text{ GFLOPS}$), mientras la fase de **All-Reduce + SGD FP64** ($I = 0.11\text{ FLOP/B}$) queda estrictamente acotada por memoria DRAM.
- *(Nota complementaria)*: Adicionalmente se evaluó la arquitectura de 2 capas ocultas en `float32` propuesta en H0 (`784-2048-1024-10`, `results/resumen_v2.csv`), confirmando que reducir a `float32` duplica el ancho SIMD y divide a la mitad el tráfico de memoria, elevando el rendimiento a **$226.6\text{ GFLOPS}$** y el *speedup* a **$2.52\times$** en `mediano` y **$2.36\times$** en `propuesta`.

---

## 7. Declaración de Uso de IA Generativa

Durante el desarrollo del proyecto se utilizaron herramientas de IA generativa como apoyo para diseñar la arquitectura de memoria compartida sin copias (`SharedMemory` + alineación a 64 bytes), estructurar las pruebas automáticas de equivalencia numérica (`verificar_v1_v2.py`), automatizar las gráficas de rendimiento/Roofline y organizar la redacción técnica. Todas las mediciones, pruebas unitarias y gráficas provienen de ejecuciones reales sobre el hardware del equipo (Intel Core i5-12400F en WSL2) y fueron revisadas y comprendidas por los integrantes para su defensa en vivo.
