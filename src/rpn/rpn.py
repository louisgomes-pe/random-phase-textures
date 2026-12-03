"""Random phase noise (RPN) texture synthesis.

Reference:
    Galerne, B., Gousseau, Y., & Morel, J. M. (2010). Random phase textures:
    Theory and synthesis. IEEE Transactions on image processing, 20(1), 257-267.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def random_phase(
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw a random phase field compatible with a real image.

    The phase is taken from the DFT of a Gaussian white noise. It is
    therefore odd, theta(-xi) = -theta(xi), so that the synthesized image
    is real. The phase at the zero frequency is set to 0 so that the mean
    of the image is preserved.
    """
    noise = rng.standard_normal(shape)
    phase = np.angle(np.fft.fft2(noise))
    phase[0, 0] = 0.0
    return phase


def rpn_gray(
    img: NDArray[np.float64],
    seed: int | None = None,
    clip: bool = False,
) -> NDArray[np.float64]:
    """Generate a random phase image from a greyscale image.

    Parameters
    ----------
    img : NDArray[np.float64]
        2D array of float64 values in [0, 1] (a greyscale image).
    seed : int or None, optional
        Seed for the random number generator. The seed will keep the
        output consistent on all calls. Without a seed, each call
        gives a new texture.
    clip : bool, optional
        Whether to clip the output image. Defaults to False.
        Clipping breaks the exact properties of the model; use clip=False for testing.
        Use clip=True when displaying the image.

    Returns
    -------
    NDArray[np.float64]
        Random phase texture.
        Its size and Fourier modulus are identical to those of the input image.

    Raises
    ------
    ValueError
        When the input array is not 2-dimensional.

    Notes
    -----
    The random phase noise of `img` is defined as

        X = IDFT(DFT(img) * exp(i * theta)),

    where theta is a random phase field (see `random_phase`). Multiplying by
    exp(i * theta) adds a random phase to the phase of the image, so the
    Fourier modulus is preserved. As a consequence, X has the same mean,
    variance and autocorrelation as `img`. Everything carried by the phase,
    such as edges and localized structures, is lost: the model is suited to
    micro-textures (sand, plaster, grain) and fails on structured ones.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Input array must be 2D. Got array of dimension {img.ndim}.")

    rng = np.random.default_rng(seed)
    phase = random_phase(img.shape, rng)

    img_dft = np.fft.fft2(img)
    # Adding a random phase leaves the Fourier modulus unchanged.
    rpn_dft = img_dft * np.exp(1j * phase)
    # The phase is odd, so the inverse DFT is real up to rounding errors
    # (about 1e-16): taking the real part discards no information.
    rpn = np.real(np.fft.ifft2(rpn_dft))

    if clip:
        rpn = np.clip(rpn, 0.0, 1.0)

    return rpn


def rpn_color(
    img: NDArray[np.float64],
    seed: int | None = None,
    clip: bool = False,
) -> NDArray[np.float64]:
    """Generate a random phase image from a color image.

    The same random phase is added to every channel, which preserves the
    colors of the input image.

    Parameters
    ----------
    img : NDArray[np.float64]
        Input image of shape (height, width, channels), with values in [0, 1].
    seed : int or None, optional
        Seed of the random number generator. The same seed gives the same
        output. Defaults to None.
    clip : bool, optional
        If True, clip the output to [0, 1] so that it can be displayed.
        Defaults to False.

    Returns
    -------
    NDArray[np.float64]
        Random phase image with the same shape as `img`.

    Raises
    ------
    ValueError
        If `img` is not a 3D array.

    Notes
    -----
    Each channel c is transformed as X_c = IDFT(DFT(img_c) * exp(i * theta)),
    with the same phase theta for every channel. The cross-spectrum between two
    channels, DFT(X_c) * conj(DFT(X_c')), is then equal to that of the input,
    because exp(i * theta) * exp(-i * theta) = 1. The correlations between
    channels, and hence the colors, are preserved. Drawing an independent phase
    for each channel would destroy them.

    Clipping breaks the exact preservation of these statistics.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3:
        raise ValueError(f"Input array must be 3D. Got array of dimension {img.ndim}.")

    rng = np.random.default_rng(seed)
    phase = random_phase(img.shape[:2], rng)
    # shape (height, width, 1) so it broadcasts over the channels
    phase = phase[..., None]

    img_dft = np.fft.fft2(img, axes=(0, 1))
    # The same phase is added to the phase of every color channel,
    # the crossed spectrum is conserved, so the colors are too.
    rpn_dft = img_dft * np.exp(1j * phase)
    # The phase is odd, so the inverse DFT is real up to rounding errors
    # (about 1e-16): taking the real part discards no information.
    rpn = np.real(np.fft.ifft2(rpn_dft, axes=(0, 1)))

    if clip:
        rpn = np.clip(rpn, 0.0, 1.0)

    return rpn
