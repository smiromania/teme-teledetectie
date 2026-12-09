import mahotas
import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops

from tdt import glcm as G

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (64, 64), dtype=np.uint8)
Q = G.quantize(IMG, 8)


@pytest.mark.parametrize("d,angle,sk_angle", [(1, 0, 0), (1, 45, 135), (1, 90, 90), (1, 135, 45), (3, 0, 0), (3, 90, 90)])
def test_glcm_matches_skimage(d, angle, sk_angle):
    # Given
    ref = graycomatrix(Q.astype(np.uint8), [d], [np.deg2rad(sk_angle)], levels=8, symmetric=True, normed=True)[:, :, 0, 0]
    # When
    P = G.glcm(Q, d, angle, 8)
    # Then
    np.testing.assert_allclose(P, ref)


def test_haralick_matches_skimage_props():
    # Given
    P = G.glcm(Q, 1, 0, 8)
    ref = graycomatrix(Q.astype(np.uint8), [1], [0], levels=8, symmetric=True, normed=True)
    # When
    f = G.haralick(P)
    # Then
    assert f[0] == pytest.approx(graycoprops(ref, "ASM")[0, 0])
    assert f[1] == pytest.approx(graycoprops(ref, "contrast")[0, 0])
    assert f[2] == pytest.approx(graycoprops(ref, "correlation")[0, 0])
    assert f[4] == pytest.approx(graycoprops(ref, "homogeneity")[0, 0])


def test_haralick_matches_mahotas():
    # Given
    ref = mahotas.features.haralick(Q, use_x_minus_y_variance=True)
    # When
    mine = np.stack([G.haralick(G.glcm(Q, 1, a, 8)) for a in (0, 135, 90, 45)])
    # Then
    delta_bits = -np.log(1 - mine[:, 12] ** 2) / (2 * np.log(2))
    np.testing.assert_allclose(mine[:, :12], ref[:, :12], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(1 - np.exp(-2 * delta_bits)), ref[:, 12], rtol=1e-6)


def test_mcc_matches_paper_definition():
    # Given
    P = G.glcm(Q, 1, 0, 8)
    px, py = P.sum(1), P.sum(0)
    L = P.shape[0]
    Qm = np.array([[sum(P[i, k] * P[j, k] / (px[i] * py[k]) for k in range(L)) for j in range(L)] for i in range(L)])
    # When
    f14 = G.haralick(P)[13]
    # Then
    assert f14 == pytest.approx(np.sqrt(np.sort(np.linalg.eigvals(Qm).real)[-2]))
