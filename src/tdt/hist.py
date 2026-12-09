"""Histograme, PMF/PDF si distante intre distributii."""
import numpy as np


def histogram(channel: np.ndarray, levels: int = 256) -> np.ndarray:
    """Numarul de aparitii pentru fiecare nivel 0..levels-1."""
    return np.bincount(channel.ravel(), minlength=levels)[:levels]


def pmf(channel: np.ndarray, levels: int = 256) -> np.ndarray:
    h = histogram(channel, levels).astype(np.float64)
    return h / h.sum()


def silverman_bandwidth(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64).ravel()
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    sigma = min(x.std(ddof=1), iqr / 1.349) if iqr > 0 else x.std(ddof=1)
    return 0.9 * sigma * x.size ** (-1 / 5)


def kde_pdf(channel: np.ndarray, grid: np.ndarray | None = None, bandwidth: float | None = None):
    """Estimator Parzen cu nucleu gaussian, calculat pe histograma (O(256*len(grid)))."""
    levels = np.arange(256, dtype=np.float64)
    grid = levels if grid is None else np.asarray(grid, np.float64)
    h = bandwidth or silverman_bandwidth(channel)
    w = pmf(channel)
    k = np.exp(-0.5 * ((grid[:, None] - levels[None, :]) / h) ** 2) / (h * np.sqrt(2 * np.pi))
    return k @ w, h


def moments(channel: np.ndarray) -> dict:
    p = pmf(channel)
    k = np.arange(p.size)
    mu = p @ k
    var = p @ (k - mu) ** 2
    sd = np.sqrt(var)
    return {
        "medie": mu,
        "dev_std": sd,
        "asimetrie": p @ ((k - mu) / sd) ** 3,
        "kurtosis": p @ ((k - mu) / sd) ** 4 - 3,
        "entropie_biti": entropy(p),
    }


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()))


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    m = p > 0
    return float((p[m] * np.log2(p[m] / (q[m] + eps))).sum())


def random_windows(img: np.ndarray, size: int, n: int, rng: np.random.Generator):
    """n ferestre size x size cu pozitii aleatoare uniforme."""
    h, w = img.shape[:2]
    rs = rng.integers(0, h - size + 1, n)
    cs = rng.integers(0, w - size + 1, n)
    return [img[r:r + size, c:c + size] for r, c in zip(rs, cs)]


def rebin(p: np.ndarray, bins: int) -> np.ndarray:
    """Agrega o PMF pe 256 niveluri in `bins` intervale egale."""
    return p.reshape(bins, -1).sum(1)
