"""Exact-frequency discrete Fourier evaluation on the physical image grid."""
import jax
import jax.numpy as jnp
import zodiax as zdx


class DirectFourierExtractor(zdx.Base):
    """Evaluate the image DFT at arbitrary (u, v), without FFT interpolation.

    Frequencies have shape (n_samples, 2), in cycles/radian, ordered (u, v).
    Pixel scale is radians/pixel: scalar, or (dy, dx) for rectangular pixels.
    The origin is ((nx-1)/2, (ny-1)/2), matching image_fft. The transform uses
    exp(-2 pi i (u*x + v*y)) and unitary 1/sqrt(nx*ny) normalisation.

    This is exact evaluation of the *sampled, finite image*, not the continuous
    infinite-field transform. Returned coefficients require a separate PSF
    reference and flux normalisation before interpreting them as visibilities.
    """
    frequencies: jax.Array
    pixel_scale: jax.Array

    def __init__(self, frequencies, pixel_scale):
        self.frequencies = jnp.asarray(frequencies, dtype=float)
        if self.frequencies.ndim != 2 or self.frequencies.shape[1] != 2:
            raise ValueError("frequencies must have shape (n_samples, 2).")
        self.pixel_scale = jnp.broadcast_to(jnp.asarray(pixel_scale, dtype=float), (2,))

    def extract(self, image):
        """Accept (..., ny, nx); return (..., n_samples) complex coefficients."""
        image = jnp.asarray(image)
        ny, nx = image.shape[-2:]
        x = (jnp.arange(nx) - (nx - 1) / 2) * self.pixel_scale[1]
        y = (jnp.arange(ny) - (ny - 1) / 2) * self.pixel_scale[0]
        wx = jnp.exp(-2j * jnp.pi * self.frequencies[:, 0, None] * x)
        wy = jnp.exp(-2j * jnp.pi * self.frequencies[:, 1, None] * y)
        # Separable contractions avoid a full (baseline, y, x) kernel cube.
        along_x = jnp.einsum("...yx,bx->...by", image, wx)
        result = jnp.einsum("...by,by->...b", along_x, wy) / jnp.sqrt(nx * ny)
        return {"coefficients": result,
                "fourier_dc": jnp.sum(image, axis=(-2, -1)) / jnp.sqrt(nx * ny)}
