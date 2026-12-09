import numpy as np
import pytest

from tdt import bow as B
from tdt import topics as T

RNG = np.random.default_rng(5)
IMGS = RNG.integers(0, 256, (4, 16, 16, 3), dtype=np.uint8)
D = B.random_dictionary(B.dense_patches(IMGS[0], 3, 1), 10)


def test_word_counts_sum_to_number_of_patches():
    # When
    C = T.word_counts(IMGS, D, 3, 2)
    # Then
    assert C.shape == (4, 10)
    assert (C.sum(1) == 7 * 7).all()
    np.testing.assert_allclose(C[1] / C[1].sum(), B.bow_histogram(IMGS[1], D, 3, 2))


def test_rank_by_topic_is_descending():
    # Given
    theta = RNG.dirichlet(np.ones(3), 20)
    # When
    order = T.rank_by_topic(theta, 1)
    # Then
    assert (np.diff(theta[order, 1]) <= 0).all()


def test_pixel_topic_map_follows_dominant_topic():
    # Given
    phi = np.full((2, 10), 0.1)
    theta = np.array([0.9, 0.1])
    # When
    M = T.pixel_topic_map(IMGS[0], D, 3, theta, phi)
    # Then
    assert M.shape == (14, 14) and (M == 0).all()


def test_topic_purity_columns_are_distributions():
    # Given
    theta = RNG.dirichlet(np.ones(4), 30)
    labels = np.repeat(np.arange(3), 10)
    # When
    P = T.topic_purity(theta, labels, 3)
    # Then
    assert P.shape == (4, 3)
    np.testing.assert_allclose(P.sum(0), 1)


def test_rank_breaks_ties_with_score():
    # Given
    theta = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
    score = np.array([[-3.0, 0], [-1.0, 0], [0.0, 0]])
    # When
    order = T.rank_by_topic(theta, 0, score)
    # Then
    assert order.tolist() == [1, 0, 2]


def test_topic_fit_is_mean_log_probability():
    # Given
    counts = np.array([[2, 0, 2]])
    phi = np.array([[0.5, 0.25, 0.25]])
    # When
    f = T.topic_fit(counts, phi)
    # Then
    assert f[0, 0] == pytest.approx((2 * np.log(0.5) + 2 * np.log(0.25)) / 4)
