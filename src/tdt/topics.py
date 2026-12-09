"""Ajutoare pentru LDA pe saci de cuvinte vizuale: matrice de frecvente, ordonare, harti de topicuri."""
import numpy as np

from tdt import bow as B


def word_counts(images, D: np.ndarray, p: int, stride: int) -> np.ndarray:
    """Matricea document x cuvant (numar de aparitii), intrarea LDA."""
    K = len(D)
    return np.array([np.bincount(B.sq_dist(B.dense_patches(im, p, stride), D).argmin(1), minlength=K) for im in images])


def rank_by_topic(theta: np.ndarray, topic: int, score: np.ndarray | None = None) -> np.ndarray:
    """Indicii imaginilor in ordinea descrescatoare a lui p(topic | imagine).

    `score` (N x T) departajeaza egalitatile, frecvente cand p(topic | imagine) ~ 1.
    """
    t = np.round(theta[:, topic], 3)
    if score is None:
        return np.argsort(-t, kind="stable")
    return np.lexsort((-score[:, topic], -t))


def topic_fit(counts: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Log-verosimilitatea medie pe cuvant a imaginii sub un singur topic: sum_w c_dw log phi_zw / N_d."""
    return counts @ np.log(phi).T / counts.sum(1, keepdims=True)


def pixel_topic_map(img: np.ndarray, D: np.ndarray, p: int, theta_d: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Topicul cel mai probabil pentru cuvantul din fiecare pozitie: argmax_z theta_dz * phi_zw."""
    W = B.word_map(img, D, p)
    post = theta_d[:, None] * phi
    return post.argmax(0)[W]


def topic_purity(theta: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Matricea topic x clasa: media lui p(topic | imagine) pe imaginile fiecarei clase."""
    return np.stack([theta[labels == c].mean(0) for c in range(n_classes)], axis=1)
