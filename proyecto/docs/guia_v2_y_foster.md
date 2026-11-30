# Diseño Paralelo (Método de Foster) y Guía Técnica de V2 (Memoria Compartida)

Este documento describe el diseño paralelo con la metodología de **Ian Foster**, la arquitectura interna de la versión **V2 en memoria compartida** (`src/mlp_v2_shm.py`), cómo conectarla con el archivo definitivo de **V1** cuando esté listo y cómo responder preguntas o hacer cambios en vivo durante la defensa oral.

---

## 1. Diseño con el Método de Foster

El entrenamiento de un Perceptrón Multicapa (MLP) mediante descenso de gradiente estocástico por mini-lotes actualiza los parámetros $\theta_t$ de forma secuencial entre iteraciones ($\theta_{t+1} = \theta_t - \eta \nabla L_B(\theta_t)$), pero dentro de cada mini-lote de tamaño $B$ el gradiente total es la suma/promedio de contribuciones independientes por imagen:

$$\nabla L_B(\theta) = \frac{1}{B} \sum_{i=1}^{B} \nabla \ell(f(x_i; \theta), y_i)$$

### Etapa 1: Particionamiento (Descomposición de dominio / datos)
- **Tareas elementales:** Para cada muestra $(x_i, y_i)$ del mini-lote actual ($i = 1, \dots, B$), evaluar la propagación hacia adelante (*forward pass*: productos matriciales + ReLU + Softmax), calcular la pérdida individual y propagar el error hacia atrás (*backward pass*) para obtener $\nabla \ell_i(\theta)$.
- **Grano fino adicional en la actualización:** El vector plano de parámetros $\theta \in \mathbb{R}^{P}$ (por ejemplo $P \approx 3.71 \times 10^6$ pesos en `784 → 2048 → 1024 → 10`) también admite descomposición de datos durante la reducción de gradientes y la actualización SGD con momento, ya que cada coordenada $\theta_j$ se actualiza de manera independiente una vez sumados sus gradientes parciales.

### Etapa 2: Comunicación
- **Lectura compartida sin copias:** En un sistema de memoria compartida (multiprocesador multinúcleo), todos los trabajadores leen simultáneamente las imágenes $X_{\text{train}}$ y el vector actual de parámetros $\theta_t$ desde bloques POSIX `SharedMemory`, sin enviar mensajes por *sockets* ni serializar arreglos con `pickle`.
- **Sincronización y reducción colectiva (*All-Reduce* en memoria compartida):**
  1. Cada trabajador $r \in \{0, \dots, p-1\}$ escribe su gradiente parcial directamente en su propia fila `grads_2d[r, :]` dentro de memoria compartida (sin bloqueos ni condiciones de carrera).
  2. **Barrera 1 (`barrier.wait()`):** garantiza que los $p$ trabajadores terminaron el *backward pass* del lote actual.
  3. **Reducción por bloques (*Reduce-Scatter* + actualización local):** el trabajador $r$ suma las $p$ filas `grads_2d[0..p-1, p_start:p_end]` únicamente sobre su sub-rango exclusivo de parámetros `[p_start, p_end)` y actualiza `params[p_start:p_end]` (y la velocidad del momento `vel[p_start:p_end]`) *in-place*.
  4. **Barrera 2 (`barrier.wait()`):** garantiza que todo el vector `params` quedó actualizado antes de iniciar el *forward pass* del siguiente mini-lote.

### Etapa 3: Aglomeración
- **De muestras individuales a sub-lotes (*shards*) matriciales:** Procesar una imagen a la vez desperdiciaría la jerarquía de caché y las unidades SIMD AVX2/FMA. Por ello se aglomeran las $B$ tareas en $p$ sub-lotes contiguos de tamaño $\lfloor B/p \rfloor$ (o $\lceil B/p \rceil$ para los primeros $B \bmod p$ procesos), ejecutando operaciones BLAS nivel 3 (`GEMM`: matriz × matriz) sobre bloques $(B_r \times d_{\text{in}}) \cdot (d_{\text{in}} \times d_{\text{out}})$.
- **Procesos persistentes (patrón SPMD):** En lugar de crear procesos o usar `Pool.map` en cada lote (lo cual introduciría milisegundos de *overhead* por iteración), se lanzan $p$ trabajadores persistentes una sola vez al inicio del entrenamiento que ejecutan todas las épocas coordinados por barreras.
- **Alineación a líneas de caché (64 bytes):** Tanto las filas de `grads_2d` como las particiones `[p_start, p_end)` de parámetros se redondean a múltiplos de 64 bytes (16 elementos `float32` u 8 elementos `float64`) para eliminar el *false sharing* entre núcleos físicos.

### Etapa 4: Mapeo
- Cada uno de los $p$ procesos trabajadores se asigna al sistema operativo sobre los núcleos físicos/lógicos del CPU (p. ej. $p \in \{1, 2, 4, 6, 8, 12\}$ en el Intel Core i5-12400F de 6 núcleos físicos y 12 hilos lógicos).
- El proceso coordinador actúa directamente como trabajador `rank = 0` (lanzando solo $p - 1$ procesos hijos) para no dejar un proceso adicional compitiendo por planificación.
- **Control estricto de hilos internos de BLAS:** Antes de importar `numpy`, cada proceso fija `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1`. Así se evita la sobre-suscripción (*oversubscription*) que ocurriría si cada uno de los $p$ procesos abriera internamente múltiples hilos de OpenBLAS (fenómeno demostrado en la Práctica 1).

---

## 2. Puntos Clave de `mlp_v2_shm.py` para la Defensa Oral

1. **¿Por qué da exactamente los mismos resultados que V1 incluso si `batch_size` no es divisible entre `p`?**
   En `mlp_core.py` (`forward_backward_shard`), cada proceso divide su gradiente local entre el tamaño **global** del lote (`actual_b`, ej. 128) y **no** entre el tamaño local de su sub-lote (`m`, ej. 21 o 22 cuando $p=6$). Al sumar los $p$ gradientes parciales:
   $$\sum_{r=0}^{p-1} \left(\frac{1}{B} \sum_{i \in S_r} \nabla \ell_i\right) = \frac{1}{B} \sum_{i=1}^{B} \nabla \ell_i$$
   En `float64` la diferencia máxima de pesos contra `Computo_secuencial_v1.py` es `2.78e-17` (épsilon de máquina IEEE-754).

2. **¿Cómo evitamos el paralelismo oculto de NumPy?**
   En las primeras líneas de `mlp_v2_shm.py` se fijan las variables `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1` **antes** de `import numpy as np`, y además se mide `cpu_over_wall` ($\sum T_{\text{CPU}} / T_{\text{wall}}$) comprobando que con $p$ procesos el uso real de CPU es $\approx p$.

3. **Modificaciones rápidas si el profesor las pide en vivo:**
   - **Cambiar número de procesos/hilos:** `--workers 4` (o `-p 6`).
   - **Cambiar arquitectura de la red:** `--layers 784,512,256,10`.
   - **Cambiar tamaño de lote, épocas o tasa de aprendizaje:** `--batch-size 256 --epochs 5 --lr 0.02`.
   - **Correr exactamente la configuración de `Computo_secuencial_v1.py`:** `--preset v1_actual -p 4`.

---

## 3. Cómo integrar el V1 definitivo cuando tu compañero lo entregue

1. **Alinear hiperparámetros:** Revisa qué capas (`--layers`), `batch_size`, `lr`, `momentum`, inicialización (`he` o `normal001`) y precisión (`float32` o `float64`) dejó tu compañero en su V1 final. `mlp_v2_shm.py` ya acepta todos esos parámetros por bandera sin tocar la lógica paralela.
2. **Validar equivalencia (25 pts de rúbrica):** En `src/verificar_v1_v2.py`, importa o llama la función de entrenamiento del V1 final dentro de `run_reference_v1_exact()` y ejecuta:
   ```bash
   cd proyecto/src
   python3 verificar_v1_v2.py
   ```
3. **Correr las 5 repeticiones oficiales y generar las gráficas (25 pts de rúbrica):** En `scripts/run_v2.sh`, en la sección marcada como `LÍNEA BASE SECUENCIAL (T_1)`, apunta al comando de V1 (o usa la línea base `p=1` si comparten los mismos hiperparámetros) y ejecuta en Ubuntu WSL2:
   ```bash
   source ~/cp-env/bin/activate
   cd /mnt/c/Users/PC/Downloads/paralelo/proyecto/src
   bash ../scripts/run_v2.sh
   cd ..
   python3 scripts/plot_v2.py
   ```
   Esto generará automáticamente `results/v2_tiempos.csv`, `results/resumen_v2.csv`, `results/v2_speedup_eficiencia.png` y `results/v2_leyes_y_desglose.png`.
