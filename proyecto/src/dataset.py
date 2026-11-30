"""
Carga directa del dataset Fashion-MNIST en formato IDX (.gz) usando solo
la biblioteca estándar de Python y NumPy (sin requerir TensorFlow ni PyTorch).
"""

from pathlib import Path
import gzip
import urllib.request
import numpy as np

# Espejos oficiales de Fashion-MNIST (Zalando Research / AWS S3 / GitHub)
BASE_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",  # Espejo rápido compatible o fallback
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]

# Usamos primero los espejos específicos de Fashion-MNIST (Zalando)
FASHION_URLS = [
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def _download_if_missing(filepath: Path, filename: str) -> None:
    if filepath.exists() and filepath.stat().st_size > 0:
        return
    filepath.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for base in FASHION_URLS:
        url = base + filename
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            tmp_path = filepath.with_suffix(".tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(filepath)
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"No se pudo descargar {filename} desde los espejos oficiales: {last_err}"
    )


def load_fashion_mnist(
    data_dir: str | Path | None = None,
    dtype: np.dtype = np.float32,
    n_train: int | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Descarga (si no existe en caché) y carga Fashion-MNIST normalizado en [0, 1].

    Retorna:
        (X_train, y_train), (X_test, y_test)
        donde X_* tiene forma (N, 784) en `dtype` y y_* tiene forma (N,) en int64.
    """
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    paths = {}
    for key, fname in FILES.items():
        p = data_dir / fname
        _download_if_missing(p, fname)
        paths[key] = p

    with gzip.open(paths["train_images"], "rb") as f:
        X_train = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(paths["train_labels"], "rb") as f:
        y_train = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)

    with gzip.open(paths["test_images"], "rb") as f:
        X_test = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(paths["test_labels"], "rb") as f:
        y_test = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)

    if n_train is not None and n_train < len(X_train):
        X_train = X_train[:n_train]
        y_train = y_train[:n_train]

    X_train = np.ascontiguousarray(X_train, dtype=dtype) / dtype(255.0)
    X_test = np.ascontiguousarray(X_test, dtype=dtype) / dtype(255.0)

    return (X_train, y_train), (X_test, y_test)
