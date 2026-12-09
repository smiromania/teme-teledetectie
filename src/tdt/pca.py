"""PCA prin descompunerea in valori proprii a matricei de covarianta."""
from dataclasses import dataclass

import numpy as np


@dataclass
class PCA:
    mean: np.ndarray          # D
    eigvals: np.ndarray       # D, descrescator
    components: np.ndarray    # D x D, coloanele sunt vectorii proprii

    @classmethod
    def fit(cls, X: np.ndarray) -> "PCA":
        X = np.asarray(X, np.float64)
        mu = X.mean(0)
        Xc = X - mu
        S = Xc.T @ Xc / (X.shape[0] - 1)
        w, V = np.linalg.eigh(S)
        order = np.argsort(w)[::-1]
        w, V = np.clip(w[order], 0, None), V[:, order]
        # Semn determinist: componenta cu modulul maxim din fiecare vector e pozitiva.
        V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
        return cls(mu, w, V)

    @property
    def explained_ratio(self) -> np.ndarray:
        return self.eigvals / self.eigvals.sum()

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        return (np.asarray(X, np.float64) - self.mean) @ self.components[:, :k]

    def inverse(self, Y: np.ndarray) -> np.ndarray:
        k = Y.shape[1]
        return Y @ self.components[:, :k].T + self.mean


def patches(gray: np.ndarray, p: int, stride: int | None = None) -> np.ndarray:
    """Patch-uri p x p ca vectori de p*p, cu pasul `stride` (implicit fara suprapunere)."""
    stride = stride or p
    g = np.asarray(gray, np.float64)
    v = np.lib.stride_tricks.sliding_window_view(g, (p, p))[::stride, ::stride]
    return v.reshape(-1, p * p)


def tile_image(vectors: np.ndarray, shape: tuple[int, int], p: int) -> np.ndarray:
    """Inversul lui `patches` pentru patch-uri fara suprapunere."""
    h, w = shape[0] // p, shape[1] // p
    return vectors.reshape(h, w, p, p).transpose(0, 2, 1, 3).reshape(h * p, w * p)


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    mse = np.mean((np.asarray(a, np.float64) - b) ** 2)
    return float(10 * np.log10(peak ** 2 / mse)) if mse > 0 else np.inf
