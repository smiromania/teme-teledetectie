import numpy as np
import pytest
from scipy.stats import gaussian_kde

from tdt import hist as H

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (64, 64), dtype=np.uint8)


def test_histogram_matches_numpy():
    # Given
    expected, _ = np.histogram(IMG, bins=256, range=(0, 256))
    # When
    h = H.histogram(IMG)
    # Then
    np.testing.assert_array_equal(h, expected)
    assert H.pmf(IMG).sum() == pytest.approx(1)


def test_kde_matches_scipy():
    # Given
    x = IMG.ravel().astype(float)
    ref = gaussian_kde(x, bw_method=lambda k: H.silverman_bandwidth(x) / x.std(ddof=1))
    # When
    pdf, _ = H.kde_pdf(IMG)
    # Then
    np.testing.assert_allclose(pdf, ref(np.arange(256)), rtol=1e-6)
