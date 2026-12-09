"""Medii, covarianta spectrala si covarianta spatiala."""
import numpy as np

# Ordinea vecinilor in vectorul 3x3: rand cu rand, centrul pe pozitia 4.
NEIGHBORS_3x3 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]


def mean_vector(X: np.ndarray) -> np.ndarray:
    """X: N x D."""
    return X.mean(0)


def covariance(X: np.ndarray) -> np.ndarray:
    """Estimator nedeplasat (N-1), X: N x D."""
    Xc = X - mean_vector(X)
    return Xc.T @ Xc / (X.shape[0] - 1)


def correlation(C: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def pixels(img: np.ndarray) -> np.ndarray:
    """H x W x C -> (H*W) x C, float64."""
    return img.reshape(-1, img.shape[-1]).astype(np.float64)


def neighborhood_vectors(gray: np.ndarray, step: int = 1) -> np.ndarray:
    """Vectorii de 9 componente ai vecinatatilor 3x3 (vecinii la distanta `step`)."""
    g = gray.astype(np.float64)
    h, w = g.shape
    m = step
    return np.stack([g[m + dr * step:h - m + dr * step, m + dc * step:w - m + dc * step].ravel()
                     for dr, dc in NEIGHBORS_3x3], axis=1)


def spatial_covariance_9x9(gray: np.ndarray, step: int = 1) -> np.ndarray:
    return covariance(neighborhood_vectors(gray, step))


def autocovariance(gray: np.ndarray, dr: int, dc: int) -> float:
    """C(dr, dc) = E[(I(m,n)-mu)(I(m+dr,n+dc)-mu)], media pe zona de suprapunere."""
    g = gray.astype(np.float64) - gray.mean()
    h, w = g.shape
    a = g[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
    b = g[max(0, dr):h - max(0, -dr) or None, max(0, dc):w - max(0, -dc) or None]
    return float((a * b).mean())


def autocorrelation_map(gray: np.ndarray, max_lag: int, stride: int = 1) -> np.ndarray:
    """rho(dr, dc) pentru dr, dc in [-max_lag, max_lag] cu pasul `stride`, calcul direct in domeniul spatial."""
    var = autocovariance(gray, 0, 0)
    lags = range(-max_lag, max_lag + 1, stride)
    return np.array([[autocovariance(gray, dr, dc) for dc in lags] for dr in lags]) / var


# Directii (dr, dc) pe un pas unitar; 0 grade = spre dreapta, unghiuri in sens trigonometric.
DIRECTIONS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def directional_autocorrelation(gray: np.ndarray, angle: int, distances) -> np.ndarray:
    dr, dc = DIRECTIONS[angle]
    var = autocovariance(gray, 0, 0)
    return np.array([autocovariance(gray, dr * d, dc * d) for d in distances]) / var


def correlation_length(rho: np.ndarray, distances, level: float = np.exp(-1)) -> float:
    """Prima distanta (interpolata liniar) la care rho scade sub `level`."""
    d = np.asarray(distances, np.float64)
    below = np.flatnonzero(rho < level)
    if below.size == 0:
        return np.inf
    k = below[0]
    if k == 0:
        return d[0]
    return float(d[k - 1] + (rho[k - 1] - level) * (d[k] - d[k - 1]) / (rho[k - 1] - rho[k]))
