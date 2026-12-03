"""Tests for the random phase noise synthesis."""

import numpy as np

from rpn import rpn_gray


def test_fourier_modulus_is_preserved():
    # Prepare: a random greyscale image with a fixed seed, so the test
    # always runs on the same data.
    img = np.random.default_rng(0).random((64, 64))

    # Run: clip=False, because clipping breaks the exact preservation.
    out = rpn_gray(img, seed=1, clip=False)

    # Check: the Fourier modulus of the output equals that of the input.
    np.testing.assert_allclose(
        np.abs(np.fft.fft2(out)),
        np.abs(np.fft.fft2(img)),
        atol=1e-10,
    )


def test_shape_is_preserved():
    # Prepare: a random greyscale image with a fixed seed, so the test
    # always runs on the same data.
    img = np.random.default_rng(0).random((64, 64))

    out = rpn_gray(img, seed=1, clip=False)

    # Check: the shapes of the input and output are the same.
    assert img.shape == out.shape


def test_mean_is_preserved():
    # Prepare: a random greyscale image with a fixed seed, so the test
    # always runs on the same data.
    img = np.random.default_rng(0).random((64, 64))

    # Run: clip=False, because clipping breaks the exact preservation.
    out = rpn_gray(img, seed=1, clip=False)

    # Check: the means of the input and output are the same.
    np.testing.assert_allclose(
        np.mean(out),
        np.mean(img),
        atol=1e-10,
    )
