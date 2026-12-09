"""Bag of Words pe patch-uri de pixeli (Cui, Schwarz, Datcu 2015): fara descriptori, dictionar k-means sau aleator."""
import numpy as np


def dense_patches(img: np.ndarray, p: int, stride: int) -> np.ndarray:
    """Patch-uri p x p (toate canalele) pe o grila densa -> (n_patch, p*p*C), valori in [0, 1]."""
    x = np.asarray(img, np.float64) / 255.0
    if x.ndim == 2:
        x = x[..., None]
    v = np.lib.stride_tricks.sliding_window_view(x, (p, p), axis=(0, 1))[::stride, ::stride]
    return v.reshape(-1, x.shape[-1] * p * p)


def sq_dist(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Distante euclidiene la patrat, N x K."""
    return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ D.T + (D ** 2).sum(1)[None, :], 0)


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    C = [X[rng.integers(len(X))]]
    d2 = sq_dist(X, C[0][None])[:, 0]
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, sq_dist(X, C[-1][None])[:, 0])
    return np.array(C)


def kmeans(X: np.ndarray, k: int, n_iter: int = 300, seed: int = 0, n_init: int = 1):
    """Algoritmul Lloyd cu initializare k-means++; cea mai buna din n_init rulari. Returneaza (centre, etichete, inertie)."""
    runs = [_lloyd(X, k, n_iter, np.random.default_rng([seed, i])) for i in range(n_init)]
    return min(runs, key=lambda r: r[2])


def _lloyd(X, k, n_iter, rng):
    C = kmeans_pp_init(X, k, rng)
    lab = None
    for _ in range(n_iter):
        d = sq_dist(X, C)
        new = d.argmin(1)
        # Punct fix: etichetele nu se mai schimba.
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            # Cluster gol: il mutam pe punctul cel mai prost reprezentat.
            C[j] = X[m].mean(0) if m.any() else X[d.min(1).argmax()]
    d = sq_dist(X, C)
    lab = d.argmin(1)
    return C, lab, float(d[np.arange(len(X)), lab].sum())


def random_dictionary(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Dictionar aleator: k patch-uri alese uniform din date (fara invatare)."""
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), k, replace=False)].copy()


def encode(X: np.ndarray, D: np.ndarray, soft_sigma: float | None = None) -> np.ndarray:
    """Hard assignment (one-hot pe cel mai apropiat cuvant) sau soft (kernel codebook gaussian)."""
    d = sq_dist(X, D)
    if soft_sigma is None:
        A = np.zeros_like(d)
        A[np.arange(len(X)), d.argmin(1)] = 1
        return A
    w = np.exp(-(d - d.min(1, keepdims=True)) / (2 * soft_sigma ** 2))
    return w / w.sum(1, keepdims=True)


def bow_histogram(img: np.ndarray, D: np.ndarray, p: int, stride: int, soft_sigma: float | None = None) -> np.ndarray:
    """Histograma normata a cuvintelor (average pooling)."""
    return encode(dense_patches(img, p, stride), D, soft_sigma).mean(0)


def word_map(img: np.ndarray, D: np.ndarray, p: int) -> np.ndarray:
    """Indicele cuvantului pentru fiecare pozitie (pas 1), pentru vizualizare."""
    X = dense_patches(img, p, 1)
    h, w = img.shape[0] - p + 1, img.shape[1] - p + 1
    return sq_dist(X, D).argmin(1).reshape(h, w)
