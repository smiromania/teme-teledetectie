import numpy as np
import pytest
from scipy.signal import correlate, correlate2d

from tdt import fourier as F

RNG = np.random.default_rng(3)


@pytest.mark.parametrize("shape", [(64,), (16, 20)])
def test_wiener_khinchin_matches_direct_circular(shape):
    # Given
    x = RNG.standard_normal(shape)
    # When
    R_fft = F.autocorr_fft(x)
    # Then
    np.testing.assert_allclose(R_fft, F.autocorr_direct_circular(x), atol=1e-12)


def test_linear_autocorr_matches_scipy_1d():
    # Given
    x = RNG.standard_normal(50)
    xc = x - x.mean()
    ref = correlate(xc, xc, mode="full", method="direct")
    # When
    R = np.fft.fftshift(F.autocorr_fft(x, circular=False))
    # Then
    np.testing.assert_allclose(R, ref, atol=1e-10)


def test_linear_autocorr_matches_scipy_2d():
    # Given
    x = RNG.standard_normal((12, 15))
    xc = x - x.mean()
    ref = correlate2d(xc, xc, mode="full")
    # When
    R = np.fft.fftshift(F.autocorr_fft(x, circular=False))
    # Then
    np.testing.assert_allclose(R, ref, atol=1e-10)


def test_power_spectrum_sums_to_variance_parseval():
    # Given
    x = RNG.standard_normal((32, 32))
    # When
    P = F.power_spectrum(x)
    # Then
    assert P.sum() / x.size == pytest.approx(x.var())


@pytest.mark.parametrize("kind", ["sin", "triangle", "sinc", "chirp"])
def test_signals_are_bounded(kind):
    # When
    s = F.signal_1d(kind)
    img = F.image_from_signal(kind)
    # Then
    assert s.shape == (512,) and np.abs(s).max() <= 1 + 1e-12
    assert img.shape == (256, 256) and np.abs(img).max() <= 1 + 1e-12


@pytest.mark.parametrize("kind", ["grating", "bricks", "random_field", "dots"])
def test_textures_have_requested_size(kind):
    # When
    t = F.texture(kind, 128)
    # Then
    assert t.shape == (128, 128) and np.isfinite(t).all() and t.std() > 0
