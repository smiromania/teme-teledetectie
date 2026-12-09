"""Autocorelatie directa si prin FFT (Wiener-Khinchin), texturi si semnale de test."""
import numpy as np


def power_spectrum(x: np.ndarray) -> np.ndarray:
    """|F{x - mu}|^2 / N, cu componenta continua eliminata."""
    xc = np.asarray(x, np.float64) - np.mean(x)
    return np.abs(np.fft.fftn(xc)) ** 2 / xc.size


def autocorr_fft(x: np.ndarray, circular: bool = True) -> np.ndarray:
    """Autocovarianta prin Wiener-Khinchin: R = F^-1{|F{x}|^2}.

    circular=True: periodizare implicita a DFT. circular=False: zero-padding la 2N-1, deci
    corelatie liniara (suma pe suprapunere, nenormata). Lag 0 este pe pozitia [0, ...].
    """
    xc = np.asarray(x, np.float64) - np.mean(x)
    if circular:
        return np.real(np.fft.ifftn(np.abs(np.fft.fftn(xc)) ** 2)) / xc.size
    shape = [2 * n - 1 for n in xc.shape]
    axes = tuple(range(xc.ndim))
    F = np.fft.fftn(xc, shape, axes=axes)
    return np.real(np.fft.ifftn(np.abs(F) ** 2, axes=axes))


def autocorr_direct_circular(x: np.ndarray) -> np.ndarray:
    """R(k) = (1/N) sum_n x(n) x(n+k mod N), calcul direct fara FFT (pentru validare, O(N^2))."""
    xc = np.asarray(x, np.float64) - np.mean(x)
    out = np.empty_like(xc)
    for k in np.ndindex(xc.shape):
        out[k] = np.mean(xc * np.roll(xc, [-s for s in k], axis=tuple(range(xc.ndim))))
    return out


def normalize_acf(R: np.ndarray) -> np.ndarray:
    """Normare la rho(0) = 1 si mutarea lag-ului 0 in centru."""
    return np.fft.fftshift(R / R.flat[0])


# --- semnale 1D -------------------------------------------------------------

def signal_1d(kind: str, n: int = 512, f0: float = 8.0, f1: float = 64.0) -> np.ndarray:
    """Semnale pe [0, 1): sin, triangle, sinc, chirp (liniar f0 -> f1 cicluri pe interval)."""
    t = np.arange(n) / n
    if kind == "sin":
        return np.sin(2 * np.pi * f0 * t)
    if kind == "triangle":
        return 2 * np.abs(2 * ((f0 * t) % 1) - 1) - 1
    if kind == "sinc":
        return np.sinc(2 * f0 * (t - 0.5))
    if kind == "chirp":
        return np.cos(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t ** 2))
    raise ValueError(kind)


def image_from_signal(kind: str, n: int = 256, f0: float = 8.0, f1: float = 48.0, angle: float = 0.0,
                      radial: bool = False) -> np.ndarray:
    """Imagine n x n care ilustreaza semnalul: unde plane pe directia `angle` sau varianta radiala."""
    y, x = (np.mgrid[:n, :n] + 0.5) / n
    if radial:
        u = np.hypot(x - 0.5, y - 0.5) * np.sqrt(2)
    else:
        th = np.deg2rad(angle)
        u = ((x - 0.5) * np.cos(th) - (y - 0.5) * np.sin(th)) + 0.5
    if kind == "sin":
        return np.sin(2 * np.pi * f0 * u)
    if kind == "triangle":
        return 2 * np.abs(2 * ((f0 * u) % 1) - 1) - 1
    if kind == "sinc":
        return np.sinc(2 * f0 * (u if radial else u - 0.5))
    if kind == "chirp":
        return np.cos(2 * np.pi * (f0 * u + 0.5 * (f1 - f0) * u ** 2))
    raise ValueError(kind)


# --- texturi sintetice 2D ----------------------------------------------------

def texture(kind: str, n: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n].astype(np.float64)
    if kind == "grating":
        # Doua retele sinusoidale oblice + zgomot alb.
        return (np.sin(2 * np.pi * (x * np.cos(0.5) + y * np.sin(0.5)) / 16)
                + 0.6 * np.sin(2 * np.pi * (x * np.cos(2.0) + y * np.sin(2.0)) / 9)
                + 0.5 * rng.standard_normal((n, n)))
    if kind == "bricks":
        # Caramizi 32 x 16 decalate pe randuri alternante, cu rosturi intunecate.
        row = (y // 16).astype(int)
        xs = (x + 16 * (row % 2)) % 32
        mortar = (xs < 2) | (y % 16 < 2)
        return np.where(mortar, 0.0, 1.0) + 0.15 * rng.standard_normal((n, n))
    if kind == "random_field":
        # Camp gaussian anizotrop: zgomot alb filtrat in frecventa.
        fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
        H = np.exp(-((fx / 0.02) ** 2 + (fy / 0.08) ** 2))
        return np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * H))
    if kind == "dots":
        # Retea de pete gaussiene cu pozitii usor perturbate.
        img = np.zeros((n, n))
        for cy in range(8, n, 21):
            for cx in range(8, n, 21):
                dy, dx = rng.normal(0, 1.5, 2)
                img += np.exp(-((x - cx - dx) ** 2 + (y - cy - dy) ** 2) / (2 * 3.0 ** 2))
        return img
    raise ValueError(kind)
