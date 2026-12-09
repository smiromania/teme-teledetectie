import numpy as np
import pytest
from skimage.util import view_as_windows

from tdt import cov as C

RNG = np.random.default_rng(1)
RGB = RNG.integers(0, 256, (40, 50, 3), dtype=np.uint8)
GRAY = RNG.integers(0, 256, (40, 50)).astype(np.uint8)


def test_mean_and_covariance_match_numpy():
    # Given
    X = C.pixels(RGB)
    # When
    mu, S = C.mean_vector(X), C.covariance(X)
    # Then
    np.testing.assert_allclose(mu, X.mean(0))
    np.testing.assert_allclose(S, np.cov(X, rowvar=False))
    np.testing.assert_allclose(C.correlation(S), np.corrcoef(X, rowvar=False))


def test_spatial_covariance_matches_window_extraction():
    # Given
    patches = view_as_windows(GRAY.astype(float), (3, 3)).reshape(-1, 9)
    # When
    S = C.spatial_covariance_9x9(GRAY)
    # Then
    np.testing.assert_allclose(S, np.cov(patches, rowvar=False))


def test_spatial_covariance_with_step_uses_dilated_neighbors():
    # Given
    g = GRAY.astype(float)
    patches = view_as_windows(g, (5, 5))[:, :, ::2, ::2].reshape(-1, 9)
    # When
    S = C.spatial_covariance_9x9(GRAY, step=2)
    # Then
    np.testing.assert_allclose(S, np.cov(patches, rowvar=False))


@pytest.mark.parametrize("dr,dc", [(0, 0), (0, 3), (2, 0), (-1, 2), (3, -4)])
def test_autocovariance_matches_bruteforce(dr, dc):
    # Given
    g = GRAY.astype(float) - GRAY.mean()
    h, w = g.shape
    pairs = [g[r, c] * g[r + dr, c + dc] for r in range(h) for c in range(w) if 0 <= r + dr < h and 0 <= c + dc < w]
    # When
    v = C.autocovariance(GRAY, dr, dc)
    # Then
    assert v == pytest.approx(np.mean(pairs))


def test_autocorrelation_map_is_centrosymmetric_and_one_at_origin():
    # When
    R = C.autocorrelation_map(GRAY, 4)
    # Then
    assert R[4, 4] == pytest.approx(1)
    np.testing.assert_allclose(R, R[::-1, ::-1])


def test_correlation_length_interpolates():
    # Given
    d = np.arange(1, 6)
    rho = np.exp(-d / 2.5)
    # When
    L = C.correlation_length(rho, d)
    # Then
    assert L == pytest.approx(2.5, abs=0.1)
