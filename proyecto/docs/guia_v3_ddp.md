# V3 — PyTorch DistributedDataParallel (DDP)

La V3 es la misma red que V1 (`784 → 128 → 10`, ReLU, entropía cruzada con LogSumExp, SGD con `lr = 0.01`, lotes de 128 en orden fijo, semillas 42–46), pero ahora el paralelismo de datos lo hace `torch.distributed` en lugar de nuestro código de memoria compartida de V2. Es lo que planteamos en la propuesta (H0): primero en CPU con backend **gloo** y luego en Kaggle con 2 GPUs T4 y backend **NCCL**.

Archivos:

| Archivo | Qué hace |
|---|---|
| `src/mlp_v3_ddp.py` | La V3. Se puede correr sola (`python mlp_v3_ddp.py -p 4`) o usarse desde otros scripts con `entrenar_v3(...)`. |
| `src/verificar_v1_v3.py` | Comprueba que V3 da los mismos pesos, pérdidas y exactitud que V1 (rúbrica: "mismos resultados que V1"). |
| `src/benchmark_v3.py` | Mide V1 y V3 con 5 semillas en los 3 tamaños de problema y guarda `results/v3_<device>_tiempos.csv`. |
| `scripts/plot_v3.py` | Genera `resumen_v3.csv` y las gráficas de speedup, eficiencia, Amdahl, Karp-Flatt, Gustafson y comunicación. |
| `notebooks/v3_kaggle_ddp.ipynb` | Corre la verificación y el benchmark en Kaggle con 2 × T4. |

## 1. Diseño con el método de Foster

**Particionamiento.** Igual que en V2: cada mini-lote de `B` imágenes se parte en `p` sub-lotes contiguos; los primeros `B mod p` procesos reciben una imagen más (`sublotes_del_proceso`). Cada proceso hace forward y backward solo con su sub-lote.

**Comunicación.** Después del backward hay que juntar los gradientes de los `p` procesos (all-reduce). En V2 lo programamos a mano con `SharedMemory` y dos barreras; en V3 lo hace DDP. DDP engancha un *hook* a cada parámetro y, en cuanto el gradiente de un grupo de parámetros (*bucket*) está listo, lanza el all-reduce de ese bucket mientras el backward sigue con las demás capas: **la comunicación se traslapa con el cómputo**.

- Con **gloo** (CPU), el all-reduce viaja por sockets TCP aunque todos los procesos estén en la misma máquina: no hay memoria compartida como en V2.
- Con **NCCL** (GPU), el all-reduce va de GPU a GPU por PCIe (las T4 de Kaggle no tienen NVLink).

**Aglomeración.** Cada proceso copia una sola vez todos sus sub-lotes de todas las épocas a un bloque contiguo (en la GPU, si se usa cuda), así no se mueven datos durante el entrenamiento. DDP junta los gradientes en buckets de hasta 25 MB para mandar pocos mensajes grandes en vez de un mensaje por tensor.

**Mapeo.** En CPU, un proceso por núcleo con `torch.set_num_threads(1)` (igual que V2: 1 hilo de BLAS por proceso). En GPU, un proceso por GPU (`cuda:0`, `cuda:1`).

## 2. Por qué da lo mismo que V1

1. **Mismos pesos iniciales:** se generan con `mlp_core.init_parameters` (el mismo `RandomState(semilla)` de V1) y se copian al modelo de PyTorch (`MLP.cargar_vector`).
2. **Misma pérdida:** `suma_perdidas` usa la fórmula de V1, `log(Σ exp(z − max)) − (z_y − max)`, con el máximo como constante (`detach`), así el gradiente es `softmax − one_hot` como en V1.
3. **Mismo gradiente total:** cada proceso divide la suma de sus pérdidas entre el `B` **global** (no entre el tamaño de su sub-lote). DDP por defecto *promedia* (divide entre `p`), así que registramos el hook `allreduce_suma`, que *suma*:

   Σ_r (1/B) Σ_{i∈r} ∇ℓ_i = (1/B) Σ_{i=1}^{B} ∇ℓ_i

   Funciona aunque `B` no sea múltiplo de `p`.
4. **Misma actualización:** `torch.optim.SGD(lr=0.01, momentum=0)` hace `W ← W − lr·∇W`, igual que V1.

Lo único distinto es la biblioteca de álgebra: V1 usa OpenBLAS (NumPy) y PyTorch usa MKL en CPU y cuBLAS en GPU. El orden de las sumas cambia, así que la igualdad no es bit a bit, pero la diferencia queda en el orden del épsilon de máquina de float64. `verificar_v1_v3.py` usa las mismas tolerancias que V1 en sus propias pruebas (`rtol = 1e-10`, `atol = 1e-12`) y exige la **misma exactitud** en prueba.

## 3. Cómo se mide la comunicación

`benchmark_v3.py` corre cada punto dos veces:

- **Normal:** con all-reduce. Es el tiempo de V3.
- **Sin comunicación:** con `ddp.no_sync()`, cada proceso actualiza con su propio gradiente parcial. El modelo que sale **no es válido**; solo sirve para medir cuánto tardaría el cómputo sin sincronizar.

La diferencia entre ambos tiempos (`sync_s`) es el costo de comunicación que no se alcanzó a esconder detrás del backward. Es la fracción que limita el speedup (Amdahl) y la que se usa para Gustafson-Barsis (α = sync_s / T_p).

## 4. Qué salió en CPU y cómo explicarlo

Medido en el AMD Ryzen 9 5900HS (Windows 11, PyTorch 2.15.0, 5 semillas):

- **V3 da los mismos resultados que V1** con todos los `p` (`max|ΔW| ≤ 6e-16`, misma exactitud).
- **En CPU, V3 es más lenta que V1** (mejor caso: `v1_512` con `p = 4`, 0.94×). No es por el cómputo: sin all-reduce, `v1_2048` con `p = 4` tarda 10.3 s contra 19.7 s de V1 (1.92×). El problema es que **gloo manda los gradientes por sockets TCP** aunque todos los procesos estén en la misma computadora, y eso se lleva entre 49% y 73% del tiempo. V2 no paga ese costo porque su all-reduce es una suma en memoria compartida; por eso V2 llega a 2.08×.
- Con `p = 1` en el modelo chico, PyTorch tarda más que NumPy (5.2 s contra 2.8 s): cada operación pasa por el despachador y por autograd, y con matrices de 128 × 784 ese costo fijo se nota. En el modelo grande ya no (18.3 s contra 19.7 s).
- Conclusión para la defensa: DDP está pensado para **varias GPUs o varias máquinas**, donde NCCL comunica por PCIe/NVLink o por red rápida. En una sola CPU, la memoria compartida (V2) es la opción correcta. Por eso la parte de GPU en Kaggle es la que importa para V3.

## 5. Comandos

```bash
cd proyecto/src
python verificar_v1_v3.py                       # V3 = V1 (CPU; y GPU si hay)
python mlp_v3_ddp.py --preset v1_base -p 4      # una corrida, 4 procesos en CPU
python benchmark_v3.py --device cpu             # V1 + V3 con p = 1, 2, 4, 6, 8
cd .. && python scripts/plot_v3.py              # tablas y gráficas
```

En Kaggle (2 × T4): abrir `notebooks/v3_kaggle_ddp.ipynb` y dar *Run All* (ver las instrucciones de la primera celda).

## 6. Cambios rápidos que pueden pedir en la defensa

| Pedido | Cómo |
|---|---|
| Cambiar número de procesos | `-p 6` (en GPU, como máximo el número de GPUs) |
| Correr en GPU | `--device cuda -p 2` (backend nccl; si no hay NCCL, como en Windows, usa gloo) |
| Usar el promedio normal de DDP | quitar la línea `ddp.register_comm_hook(None, allreduce_suma)`; entonces hay que multiplicar la pérdida por `p` para que el gradiente siga siendo el de V1 |
| Cambiar la arquitectura | `--layers 784,512,256,10` |
| Cambiar lote, épocas o lr | `--batch-size 256 --epochs 3 --lr 0.02` |
| SGD con momento | `--momentum 0.9` |
| Precisión simple | `--dtype float32` (más rápido en GPU; ya no es bit a bit igual a V1) |
| Ver cuánto cuesta comunicar | `--sin-comunicacion` y comparar el tiempo con la corrida normal |
