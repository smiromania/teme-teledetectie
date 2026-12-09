import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from tdt.pca import PCA, patches, psnr, tile_image

RNG = np.random.default_rng(2)
X = RNG.standard_normal((500, 6)) @ RNG.standard_normal((6, 6)) + 3


def test_pca_matches_sklearn():
    # Given
    ref = SkPCA().fit(X)
    # When
    p = PCA.fit(X)
    # Then
    np.testing.assert_allclose(p.eigvals, ref.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(np.abs(p.components.T), np.abs(ref.components_), atol=1e-8)
    np.testing.assert_allclose(np.abs(p.transform(X)), np.abs(ref.transform(X)), atol=1e-8)


def test_pca_full_reconstruction_is_exact():
    # Given
    p = PCA.fit(X)
    # When
    Xr = p.inverse(p.transform(X))
    # Then
    np.testing.assert_allclose(Xr, X, atol=1e-10)


def test_reconstruction_error_equals_discarded_variance():
    # Given
    p = PCA.fit(X)
    k = 3
    # When
    Xr = p.inverse(p.transform(X, k))
    # Then
    err = ((X - Xr) ** 2).sum(1).sum() / (X.shape[0] - 1)
    assert err == pytest.approx(p.eigvals[k:].sum())


def test_patches_roundtrip():
    # Given
    img = RNG.integers(0, 256, (32, 48)).astype(float)
    # When
    v = patches(img, 8)
    # Then
    assert v.shape == (4 * 6, 64)
    np.testing.assert_array_equal(tile_image(v, img.shape, 8), img)
    assert psnr(img, img) == np.inf
