"""Tests for the random phase noise synthesis."""

import numpy as np
import pytest

from rpn import rpn_gray


@pytest.fixture
def img():
    """Random greyscale image with a fixed seed, shared by several tests."""
    return np.random.default_rng(0).random((64, 64))


@pytest.mark.parametrize("shape", [(64, 64), (63, 63), (64, 48)])
def test_fourier_modulus_is_preserved(shape):
    # Odd and non-square shapes have a different frequency structure.
    img = np.random.default_rng(0).random(shape)
    out = rpn_gray(img, seed=1, clip=False)
    np.testing.assert_allclose(
        np.abs(np.fft.fft2(out)),
        np.abs(np.fft.fft2(img)),
        atol=1e-10,
    )


def test_shape_is_preserved(img):
    out = rpn_gray(img, seed=1)
    assert out.shape == img.shape


def test_mean_is_preserved(img):
    out = rpn_gray(img, seed=1, clip=False)
    np.testing.assert_allclose(out.mean(), img.mean(), atol=1e-10)


def test_variance_is_preserved(img):
    # Parseval: same Fourier modulus implies same energy, hence same variance.
    out = rpn_gray(img, seed=1, clip=False)
    np.testing.assert_allclose(out.var(), img.var(), atol=1e-10)


def test_same_seed_gives_same_output(img):
    out_1 = rpn_gray(img, seed=42)
    out_2 = rpn_gray(img, seed=42)
    np.testing.assert_array_equal(out_1, out_2)


def test_different_seeds_give_different_outputs(img):
    out_1 = rpn_gray(img, seed=1)
    out_2 = rpn_gray(img, seed=2)
    assert not np.allclose(out_1, out_2)


def test_clip_keeps_values_in_unit_interval(img):
    out = rpn_gray(img, seed=1, clip=True)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_non_2d_input_raises_value_error():
    with pytest.raises(ValueError):
        rpn_gray(np.zeros((8, 8, 3)))
