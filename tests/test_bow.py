import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from tdt import bow as B

RNG = np.random.default_rng(4)
CENTERS = RNG.uniform(0, 1, (5, 4)) * 10
X = np.concatenate([c + 0.3 * RNG.standard_normal((200, 4)) for c in CENTERS])


def test_sq_dist_matches_bruteforce():
    # Given
    D = X[:7]
    # When
    d = B.sq_dist(X, D)
    # Then
    np.testing.assert_allclose(d, ((X[:, None, :] - D[None]) ** 2).sum(-1), atol=1e-9)


def test_kmeans_matches_sklearn():
    # Given
    ref = KMeans(5, n_init=10, random_state=0).fit(X)
    # When
    C, lab, inertia = B.kmeans(X, 5, seed=0, n_init=10)
    # Then
    assert inertia == pytest.approx(ref.inertia_, rel=1e-6)
    assert adjusted_rand_score(lab, ref.labels_) == pytest.approx(1)


def test_kmeans_result_is_a_lloyd_fixed_point():
    # Given
    C, lab, inertia = B.kmeans(X, 8, seed=1)
    # When
    ref = KMeans(8, init=C, n_init=1).fit(X)
    # Then
    np.testing.assert_allclose(ref.cluster_centers_, C, atol=1e-6)
    assert ref.inertia_ == pytest.approx(inertia, rel=1e-6)


def test_dense_patches_shape_and_range():
    # Given
    img = RNG.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    # When
    P = B.dense_patches(img, 5, 2)
    # Then
    assert P.shape == (30 * 30, 75)
    assert P.min() >= 0 and P.max() <= 1
    np.testing.assert_allclose(P[0].reshape(3, 5, 5).transpose(1, 2, 0), img[:5, :5] / 255)


def test_hard_and_soft_histograms_are_distributions():
    # Given
    img = RNG.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    D = B.random_dictionary(B.dense_patches(img, 3, 1), 16)
    # When
    hard = B.bow_histogram(img, D, 3, 1)
    soft = B.bow_histogram(img, D, 3, 1, soft_sigma=0.1)
    # Then
    assert hard.sum() == pytest.approx(1) and soft.sum() == pytest.approx(1)
    assert set(np.unique(B.encode(B.dense_patches(img, 3, 1), D))) <= {0.0, 1.0}


def test_word_map_assigns_each_position():
    # Given
    img = RNG.integers(0, 256, (20, 24, 3), dtype=np.uint8)
    D = B.random_dictionary(B.dense_patches(img, 3, 1), 8)
    # When
    W = B.word_map(img, D, 3)
    # Then
    assert W.shape == (18, 22) and W.max() < 8
