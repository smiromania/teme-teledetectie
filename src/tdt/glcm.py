"""Matrici de co-ocurenta (GLCM) si cei 14 parametri Haralick (1973)."""
import numpy as np

# Deplasarea (dr, dc) pentru unghiurile din articol, axa randurilor in jos.
OFFSETS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}

FEATURE_NAMES = (
    "f1 ASM (energie)", "f2 contrast", "f3 corelatie", "f4 varianta (sum of squares)",
    "f5 IDM (omogenitate)", "f6 sum average", "f7 sum variance", "f8 sum entropy",
    "f9 entropie", "f10 difference variance", "f11 difference entropy",
    "f12 IMC1", "f13 IMC2", "f14 MCC",
)


def quantize(gray: np.ndarray, levels: int) -> np.ndarray:
    """Cuantizare uniforma 0..255 -> 0..levels-1."""
    return (gray.astype(np.uint16) * levels // 256).astype(np.intp)


def glcm(q: np.ndarray, distance: int = 1, angle: int = 0, levels: int = 8,
         symmetric: bool = True, normed: bool = True) -> np.ndarray:
    """P(i, j | d, theta) pentru o imagine cuantizata q."""
    dr, dc = (distance * s for s in OFFSETS[angle])
    h, w = q.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    a = q[r0:r1, c0:c1]
    b = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    P = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    if symmetric:
        P = P + P.T
    return P / P.sum() if normed else P


def _H(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def haralick(P: np.ndarray) -> np.ndarray:
    """Cei 14 parametri pentru o GLCM normata. Nivelurile sunt indexate de la 0, entropiile in biti."""
    P = P / P.sum()
    L = P.shape[0]
    k = np.arange(L, dtype=np.float64)
    i, j = np.meshgrid(k, k, indexing="ij")
    px, py = P.sum(1), P.sum(0)
    mx, my = px @ k, py @ k
    sx, sy = np.sqrt(px @ (k - mx) ** 2), np.sqrt(py @ (k - my) ** 2)
    p_sum = np.bincount((i + j).astype(int).ravel(), P.ravel(), minlength=2 * L - 1)
    p_diff = np.bincount(np.abs(i - j).astype(int).ravel(), P.ravel(), minlength=L)
    ks, kd = np.arange(2 * L - 1), np.arange(L)

    f = np.empty(14)
    f[0] = (P ** 2).sum()
    f[1] = kd ** 2 @ p_diff
    f[2] = ((i * j * P).sum() - mx * my) / (sx * sy) if sx * sy > 0 else 1.0
    f[3] = ((i - mx) ** 2 * P).sum()
    f[4] = (P / (1 + (i - j) ** 2)).sum()
    f[5] = ks @ p_sum
    # Haralick foloseste f8 in loc de f6 aici (greseala de tipar); varianta corecta e cu f6.
    f[6] = (ks - f[5]) ** 2 @ p_sum
    f[7] = _H(p_sum)
    f[8] = hxy = _H(P)
    mu_d = kd @ p_diff
    f[9] = (kd - mu_d) ** 2 @ p_diff
    f[10] = _H(p_diff)
    hx, hy = _H(px), _H(py)
    outer = np.outer(px, py)
    m = P > 0
    hxy1 = -(P[m] * np.log2(outer[m])).sum()
    hxy2 = _H(outer)
    f[11] = (hxy - hxy1) / max(hx, hy) if max(hx, hy) > 0 else 0.0
    # Exponentiala cere entropii in nati.
    f[12] = np.sqrt(max(0.0, 1 - np.exp(-2 * (hxy2 - hxy) * np.log(2))))
    nz = (px > 0) & (py > 0)
    Pn = P[np.ix_(nz, nz)]
    Q = (Pn / px[nz][:, None]) @ (Pn / py[nz][None, :]).T
    ev = np.sort(np.abs(np.linalg.eigvals(Q)))[::-1]
    f[13] = np.sqrt(ev[1]) if ev.size > 1 else 0.0
    return f


def haralick_all_angles(q: np.ndarray, distance: int = 1, levels: int = 8) -> np.ndarray:
    """Matrice 4x14: o linie pentru fiecare unghi din OFFSETS."""
    return np.stack([haralick(glcm(q, distance, a, levels)) for a in OFFSETS])
