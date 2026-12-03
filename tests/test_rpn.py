import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from rpn import rpn_color, rpn_gray


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return rng.random((64, 64))


@pytest.fixture
def img_color():
    # Non-square on purpose, to catch FFTs computed on the wrong axes.
    rng = np.random.default_rng(0)
    return rng.random((64, 48, 3))


# Greyscale


@pytest.mark.parametrize("shape", [(64, 64), (63, 63), (64, 48)])
def test_fourier_modulus_is_preserved(shape):
    img = np.random.default_rng(0).random(shape)
    out = rpn_gray(img, seed=1)
    assert_allclose(np.abs(np.fft.fft2(out)), np.abs(np.fft.fft2(img)), atol=1e-8)


def test_shape_is_preserved(img):
    out = rpn_gray(img, seed=1)
    assert out.shape == img.shape


def test_mean_is_preserved(img):
    out = rpn_gray(img, seed=1)
    assert_allclose(out.mean(), img.mean())


def test_variance_is_preserved(img):
    out = rpn_gray(img, seed=1)
    assert_allclose(out.var(), img.var())


def test_same_seed_gives_same_output(img):
    assert_array_equal(rpn_gray(img, seed=42), rpn_gray(img, seed=42))


def test_different_seeds_give_different_outputs(img):
    assert not np.allclose(rpn_gray(img, seed=1), rpn_gray(img, seed=2))


def test_clip_keeps_values_in_unit_interval(img):
    out = rpn_gray(img, seed=1, clip=True)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_non_2d_input_raises_value_error():
    with pytest.raises(ValueError, match="2D"):
        rpn_gray(np.zeros((8, 8, 3)))


# Color


def test_color_shape_is_preserved(img_color):
    out = rpn_color(img_color, seed=1)
    assert out.shape == img_color.shape


def test_color_fourier_modulus_is_preserved_per_channel(img_color):
    out = rpn_color(img_color, seed=1)
    modulus_in = np.abs(np.fft.fft2(img_color, axes=(0, 1)))
    modulus_out = np.abs(np.fft.fft2(out, axes=(0, 1)))
    assert_allclose(modulus_out, modulus_in, atol=1e-8)


@pytest.mark.parametrize(("c1", "c2"), [(0, 1), (0, 2), (1, 2)])
def test_color_cross_spectrum_is_preserved(img_color, c1, c2):
    out = rpn_color(img_color, seed=1)
    dft_in = np.fft.fft2(img_color, axes=(0, 1))
    dft_out = np.fft.fft2(out, axes=(0, 1))
    cross_in = dft_in[..., c1] * np.conj(dft_in[..., c2])
    cross_out = dft_out[..., c1] * np.conj(dft_out[..., c2])
    assert_allclose(cross_out, cross_in, atol=1e-8)


def test_color_mean_is_preserved_per_channel(img_color):
    out = rpn_color(img_color, seed=1)
    assert_allclose(out.mean(axis=(0, 1)), img_color.mean(axis=(0, 1)))


def test_color_same_seed_gives_same_output(img_color):
    assert_array_equal(rpn_color(img_color, seed=42), rpn_color(img_color, seed=42))


@pytest.mark.parametrize("shape", [(64, 48), (2, 64, 48, 3)])
def test_color_non_3d_input_raises_value_error(shape):
    with pytest.raises(ValueError, match="3D"):
        rpn_color(np.zeros(shape))
