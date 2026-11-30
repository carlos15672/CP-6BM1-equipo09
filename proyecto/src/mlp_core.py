"""
Núcleo matemático del Perceptrón Multicapa (MLP) en NumPy.
Alineado bit a bit con `mlp_v1_secuencial.py` (RandomState, ReLU, Softmax + LogSumExp
exacto y gradiente normalizado por tamaño global del mini-lote) para garantizar
equivalencia numérica exacta entre V1 y V2.
"""

from __future__ import annotations
import numpy as np


def parse_layers(layers_str: str) -> list[int]:
    """Convierte '784,128,10' o '784,2048,1024,10' en una lista de enteros."""
    dims = [int(x.strip()) for x in layers_str.split(",") if x.strip()]
    if len(dims) < 2:
        raise ValueError("Se requieren al menos capa de entrada y salida, ej. 784,128,10")
    return dims


def build_param_layout(layer_sizes: list[int]) -> tuple[list[dict], int]:
    """
    Calcula los desplazamientos (offsets) para almacenar todos los pesos W_l y sesgos b_l
    dentro de un único vector 1D contiguo (ideal para SharedMemory y All-Reduce).
    """
    layout = []
    offset = 0
    for l_idx in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[l_idx]
        fan_out = layer_sizes[l_idx + 1]
        w_size = fan_in * fan_out
        b_size = fan_out
        layout.append(
            {
                "w_offset": offset,
                "w_size": w_size,
                "w_shape": (fan_in, fan_out),
                "b_offset": offset + w_size,
                "b_size": b_size,
                "b_shape": (1, fan_out),
            }
        )
        offset += w_size + b_size
    return layout, offset


def unpack_views(
    flat_buffer: np.ndarray, layout: list[dict]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Crea vistas 2D (W_views, b_views) sobre un arreglo 1D contiguo SIN copiar memoria.
    """
    W_views = []
    b_views = []
    for item in layout:
        w_off, w_sz, w_shp = item["w_offset"], item["w_size"], item["w_shape"]
        b_off, b_sz, b_shp = item["b_offset"], item["b_size"], item["b_shape"]
        W_views.append(flat_buffer[w_off : w_off + w_sz].reshape(w_shp))
        b_views.append(flat_buffer[b_off : b_off + b_sz].reshape(b_shp))
    return W_views, b_views


def init_parameters(
    layer_sizes: list[int],
    seed: int = 42,
    init_mode: str = "normal001",
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """
    Inicializa los parámetros del MLP en un vector 1D contiguo usando RandomState(seed).
    - 'normal001': idéntico a mlp_v1_secuencial.inicializar(semilla) (randn * 0.01 y ceros).
    - 'he': inicialización de He sqrt(2 / fan_in), útil para redes profundas con ReLU.
    """
    layout, total_params = build_param_layout(layer_sizes)
    flat = np.zeros(total_params, dtype=dtype)
    W_views, b_views = unpack_views(flat, layout)

    rng = np.random.RandomState(seed)
    for W, b in zip(W_views, b_views):
        fan_in, fan_out = W.shape
        if init_mode == "normal001":
            scale = 0.01
        elif init_mode == "he":
            scale = np.sqrt(2.0 / fan_in)
        else:
            raise ValueError(f"Modo de inicialización desconocido: {init_mode}")

        W_init = rng.randn(fan_in, fan_out) * scale
        W[:] = W_init.astype(dtype, copy=False)
        b.fill(0.0)

    return flat


def forward_backward_shard(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    W_views: list[np.ndarray],
    b_views: list[np.ndarray],
    dW_views: list[np.ndarray],
    db_views: list[np.ndarray],
    global_batch_size: int,
) -> float:
    """
    Ejecuta Forward + Loss (LogSumExp exacto de V1) + Backward sobre un sub-lote del mini-batch.

    Retorna la SUMA de pérdidas de las muestras de este sub-lote (`sum_i ell_i`) para que
    al sumar sobre todos los procesos y dividir entre `len(X_train)` al cierre de la época
    coincida exactamente con `perdida_total / len(X_train)` de V1.

    Los gradientes se normalizan por `global_batch_size` (B total) para que:
        sum_{r=0}^{p-1} grad_r == (1 / B) * sum_{i=1}^{B} grad_i
    incluso si B no es divisible entre p.
    """
    m = X_sub.shape[0]
    num_layers = len(W_views)

    if m == 0:
        for dW, db in zip(dW_views, db_views):
            dW.fill(0.0)
            db.fill(0.0)
        return 0.0

    # --- Forward pass ---
    activations = [X_sub]
    pre_activations = []

    a = X_sub
    for l_idx in range(num_layers - 1):
        z = a @ W_views[l_idx] + b_views[l_idx]
        pre_activations.append(z)
        a = np.maximum(0, z)  # ReLU
        activations.append(a)

    # Capa de salida con desplazamiento estable idéntico a V1 (forward_salida + perdida)
    z_out = a @ W_views[-1] + b_views[-1]
    z_out -= np.max(z_out, axis=1, keepdims=True)
    exp_z = np.exp(z_out)
    suma = np.sum(exp_z, axis=1, keepdims=True)
    probs = exp_z / suma

    # Pérdida LogSumExp acumulada del sub-lote (sin eps artificial, idéntico a V1)
    idx_m = np.arange(m)
    loss_sum = float(np.sum(np.log(suma[:, 0]) - z_out[idx_m, y_sub]))

    # --- Backward pass ---
    dz = probs  # reutilizamos el arreglo probs in-place
    dz[idx_m, y_sub] -= 1.0
    dz /= float(global_batch_size)

    for l_idx in range(num_layers - 1, -1, -1):
        a_prev = activations[l_idx]
        # Escritura directa en memoria compartida (cero copias temporales)
        np.matmul(a_prev.T, dz, out=dW_views[l_idx])
        np.sum(dz, axis=0, keepdims=True, out=db_views[l_idx])

        if l_idx > 0:
            da_prev = dz @ W_views[l_idx].T
            da_prev *= (pre_activations[l_idx - 1] > 0)
            dz = da_prev

    return loss_sum


def evaluate_model(
    X: np.ndarray,
    y: np.ndarray,
    W_views: list[np.ndarray],
    b_views: list[np.ndarray],
    batch_size: int = 2048,
) -> tuple[float, float]:
    """
    Calcula (accuracy_pct, test_loss) con exactamente la misma fórmula LogSumExp que V1.
    """
    correct = 0
    total_loss = 0.0
    n = X.shape[0]
    num_layers = len(W_views)

    for start in range(0, n, batch_size):
        a = X[start : start + batch_size]
        y_b = y[start : start + batch_size]
        m = len(y_b)
        for l_idx in range(num_layers - 1):
            a = np.maximum(0, a @ W_views[l_idx] + b_views[l_idx])
        z_out = a @ W_views[-1] + b_views[-1]
        z_out -= np.max(z_out, axis=1, keepdims=True)
        exp_z = np.exp(z_out)
        suma = np.sum(exp_z, axis=1, keepdims=True)
        total_loss += float(np.sum(np.log(suma[:, 0]) - z_out[np.arange(m), y_b]))
        preds = np.argmax(z_out, axis=1)
        correct += int(np.sum(preds == y_b))

    return (correct / float(n)) * 100.0, total_loss / float(n)


def evaluate_accuracy(
    X: np.ndarray,
    y: np.ndarray,
    W_views: list[np.ndarray],
    b_views: list[np.ndarray],
    batch_size: int = 2048,
) -> float:
    acc, _ = evaluate_model(X, y, W_views, b_views, batch_size=batch_size)
    return acc


def flops_per_epoch(n_samples: int, layer_sizes: list[int]) -> float:
    """
    FLOPs aproximados en las multiplicaciones matriciales por época:
    - Forward: 2 * m * fan_in * fan_out en todas las capas
    - Backward dW: 2 * m * fan_in * fan_out en todas las capas
    - Backward dA: 2 * m * fan_in * fan_out en capas l = 1 .. L-1
    """
    ops_per_sample = 0
    num_layers = len(layer_sizes) - 1
    for l_idx in range(num_layers):
        fan_in = layer_sizes[l_idx]
        fan_out = layer_sizes[l_idx + 1]
        ops_per_sample += 4 * fan_in * fan_out
        if l_idx > 0:
            ops_per_sample += 2 * fan_in * fan_out
    return float(n_samples) * float(ops_per_sample)
