# random-phase-textures
[![Tests](https://github.com/louisgomes-pe/random-phase-textures/actions/workflows/tests.yml/badge.svg)](https://github.com/louisgomes-pe/random-phase-textures/actions/workflows/tests.yml)

Texture synthesis with random phase noise (RPN), following
Galerne, Gousseau and Morel (2011).

Given an example texture, the RPN keeps the modulus of its discrete Fourier
transform and replaces its phase by a random one. The result is a new texture
with the same second-order statistics as the example.

## The model

For a greyscale image $u$, the random phase noise is

$$X = \mathcal{F}^{-1}\big(\hat u \, e^{i\theta}\big),$$

where $\hat u$ is the DFT of $u$ and $\theta$ is a random phase field. The phase
$\theta$ is taken from the DFT of a Gaussian white noise, so that it is odd and
$X$ is real. Its value at the zero frequency is set to $0$, so that $X$ has the
same mean as $u$.

![Random phase noise on a gravel texture](docs/rpn_example.png)

The RPN keeps the Fourier modulus exactly. By Parseval's theorem, the energy is
unchanged, and since the mean is also preserved, so is the variance. The
autocorrelation, which is the inverse DFT of the squared modulus, is preserved
too.

The histogram, however, is not. Localized structures, such as bright isolated
spots or edges, are carried by the alignment of phases across frequencies. By
drawing the phases at random, the RPN spreads the same energy uniformly over
the image: each pixel becomes a sum of many waves with random phases, and its
values become approximately Gaussian around the mean. Extreme values disappear.

As a consequence, the model works well on micro-textures (sand, plaster, grain)
and fails on structured textures (bricks, text, regular patterns).

## Installation

```bash
git clone https://github.com/louisgomes-pe/random-phase-textures.git
cd random-phase-textures
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,demo]"
```

## Usage

```python
import matplotlib.pyplot as plt
from rpn import rpn_gray

img = plt.imread("my_texture.png")  # greyscale image, values in [0, 1]
texture = rpn_gray(img, seed=0, clip=True)
```

Use `clip=True` to display the result. Clipping breaks the exact preservation
of the spectrum, so the tests use `clip=False`.

See notebooks/demo.ipynb for a full demo.

## Tests

```bash
pytest -v
```

The tests check the mathematical properties of the model (Fourier modulus,
mean and variance preserved), on square, odd-sized and non-square images, as
well as the reproducibility with a fixed seed.

## Reference

B. Galerne, Y. Gousseau and J.-M. Morel. Random phase textures: Theory and
synthesis. *IEEE Transactions on Image Processing*, 20(1):257–267, 2011.

## License

MIT, see [LICENSE](LICENSE).
