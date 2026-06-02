import numpy as np
from typing import Tuple




def normalize(X: np.ndarray) -> np.ndarray:
    """Normalise les features entre 0 et 1 (min-max scaling)."""
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    denom = X_max - X_min
    denom[denom == 0] = 1  # éviter la division par zéro
    return (X - X_min) / denom




def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Découpe les données en ensembles train et test."""
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))
    split = int(len(X) * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]




def one_hot_encode(y: np.ndarray) -> np.ndarray:
    """Encode un vecteur de labels en matrice one-hot."""
    classes = np.unique(y)
    return (y[:, None] == classes[None, :]).astype(int)
