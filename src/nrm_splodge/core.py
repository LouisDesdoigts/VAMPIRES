"""Small, differentiable optical model and independent Fourier projections.

Convention: the detector and pupil grids are centred at zero; array axes are
(y, x). The image transform uses exp(-2 pi i u.x). With dLux's forward
propagation, K_ij = FT(E_i E_j*) peaks at (r_j-r_i)/wavelength and has
coefficient exp(i(phi_i-phi_j)) for unit-amplitude, piston-only hole fields.
No image window, pixel-area integration, noise correction or calibration.
"""
import jax
import jax.numpy as jnp
import dLux as dl
import dLux.utils as dlu
import zodiax as zdx
import equinox as eqx


def image_fft(image):
    """Unitary image FFT referenced to the physical half-pixel grid centre.

    Works for odd/even dimensions and leading batch dimensions. Unlike a plain
    fftshift/ifftshift pair, includes the half-pixel phase for even-sized grids.
    Frequencies are returned in ascending order, with DC at (ny//2, nx//2).
    """
    ny, nx = image.shape[-2:]
    fy = jnp.fft.fftshift(jnp.fft.fftfreq(ny))
    fx = jnp.fft.fftshift(jnp.fft.fftfreq(nx))
    phase = jnp.exp(2j * jnp.pi * (
        fy[:, None] * ((ny - 1) / 2) + fx[None, :] * ((nx - 1) / 2)))
    return jnp.fft.fftshift(jnp.fft.fft2(image, norm="ortho"), axes=(-2, -1)) * phase


class NRMModel(zdx.Base):
    """Circular or regular hexagonal holes propagated with dLux's MFT.

    Holes each have unit sampled pupil power. `hole_diameter` and `centres`
    are metres, wavelength is metres, and image pixel scale is radians/pixel.
    For hexagons, `hole_diameter` means flat-to-flat width, NOT circumdiameter.
    Shapes, sizes and vertex angles may be specified per hole. Angles are
    radians; a zero-angle hexagon has horizontal top and bottom edges.
    A one-pupil-pixel softened edge supports local geometry derivatives; these
    are derivatives of this discretised model, not a convergence guarantee.
    """
    centres: jax.Array
    hole_diameter: jax.Array
    wavelength: jax.Array
    pupil_grid: dlu.Grid
    image_grid: dlu.Grid
    pairs: jax.Array
    hole_shapes: tuple = eqx.field(static=True)
    hole_angles: jax.Array
    edge: float = eqx.field(static=True)

    def __init__(self, centres, hole_diameter=0.7, wavelength=750e-9,
                 pupil_n=192, pupil_extent=8.5, image_n=256,
                 pixel_scale=6.0 * jnp.pi / (180 * 3600 * 1000),
                 hole_shape="circle", hole_angle=0.0, edge=1.0):
        self.centres = jnp.asarray(centres, dtype=float)
        if self.centres.ndim != 2 or self.centres.shape[1] != 2 or len(self.centres) < 2:
            raise ValueError("centres must have shape (n_holes >= 2, 2).")
        self.hole_diameter = jnp.asarray(hole_diameter, dtype=float)
        self.hole_shapes = ((hole_shape,) * len(self.centres) if isinstance(hole_shape, str)
                            else tuple(hole_shape))
        if len(self.hole_shapes) != len(self.centres) or any(
                s not in ("circle", "regular_hexagon") for s in self.hole_shapes):
            raise ValueError("Supply circle or regular_hexagon for each hole.")
        self.hole_angles = jnp.broadcast_to(jnp.asarray(hole_angle, dtype=float), (len(self.centres),))
        self.edge = edge
        self.wavelength = jnp.asarray(wavelength, dtype=float)
        self.pupil_grid = dlu.Grid(n=pupil_n, diam=pupil_extent, unit="m")
        self.image_grid = dlu.Grid(n=image_n, d=pixel_scale, unit="rad")
        self.pairs = jnp.stack(jnp.triu_indices(len(self.centres), 1), axis=-1)

    @property
    def baselines(self):
        """Fourier-peak orientation r_j-r_i, in metres."""
        i, j = self.pairs.T
        return self.centres[j] - self.centres[i]

    def pupils(self):
        sizes = jnp.broadcast_to(self.hole_diameter, (len(self.centres),))
        def hole(k, shape):
            transform = dlu.Affine(translation=self.centres[k], rotation=self.hole_angles[k])
            if shape == "circle":
                aperture = dlu.Circle(sizes[k], edge=self.edge, transform=transform)
            else:
                aperture = dlu.RegularPolygon(6, 2 * sizes[k] / jnp.sqrt(3),
                                               edge=self.edge, transform=transform)
            amplitude = aperture(self.pupil_grid)
            return amplitude / jnp.sqrt(jnp.sum(amplitude ** 2))
        return jnp.stack([hole(k, shape) for k, shape in enumerate(self.hole_shapes)])

    def fields(self):
        """Complex detector fields, one per hole; no per-image renormalisation."""
        propagator = dlu.Propagator(self.image_grid)
        def propagate(pupil):
            wf = dl.Wavefront(self.wavelength, grid=self.pupil_grid,
                             phasor=pupil.astype(complex))
            return wf.propagate(propagator).phasor
        return jax.vmap(propagate)(self.pupils())

    def image(self, pistons, fields=None):
        """Coherent point-source image with hole pistons in radians."""
        fields = self.fields() if fields is None else fields
        return jnp.abs(jnp.sum(fields * jnp.exp(1j * pistons[:, None, None]), axis=0)) ** 2


class SplodgeExtractor(zdx.Base):
    """Unit-response, uniform-weight matched projections; no joint deblending.

    Full-grid kernels retain finite-field sidelobes. A diagonal normalisation
    does NOT remove cross-talk. `response_matrix` exposes the response from all
    positive, conjugate and DC kernels. Rebuild from model.fields() when optical
    parameters change; cached kernels do not track a separately edited model.
    """
    kernels: jax.Array
    dc_kernel: jax.Array
    reverse_kernels: jax.Array
    pairs: jax.Array

    def __init__(self, fields, pairs):
        self.pairs = jnp.asarray(pairs)
        i, j = self.pairs.T
        terms = fields[i] * jnp.conj(fields[j])
        self.kernels = image_fft(terms)
        self.reverse_kernels = image_fft(jnp.conj(terms))
        self.dc_kernel = image_fft(jnp.sum(jnp.abs(fields) ** 2, axis=0))

    def extract(self, image):
        """Return raw complex coefficients and the measured Fourier DC.

        Accepts (..., ny, nx). Coefficients have shape (..., n_baselines).
        Expected unit modulus for this equal-throughput point-source model;
        these are not yet photometrically normalised science visibilities.
        """
        spectrum = image_fft(image)
        norms = jnp.sum(jnp.abs(self.kernels) ** 2, axis=(-2, -1))
        coefficients = jnp.einsum("byx,...yx->...b", self.kernels.conj(), spectrum) / norms
        ny, nx = image.shape[-2:]
        return {"coefficients": coefficients, "fourier_dc": spectrum[..., ny//2, nx//2]}

    def all_kernels(self):
        return jnp.concatenate([self.dc_kernel[None], self.kernels, self.reverse_kernels])

    def response_matrix(self):
        """R_ab = <K_a,K_b>/<K_a,K_a>; diagonal is one."""
        flat = self.all_kernels().reshape(1 + 2 * len(self.pairs), -1)
        gram = flat.conj() @ flat.T
        return gram / jnp.real(jnp.diag(gram))[:, None]

    def normalised_gram(self):
        flat = self.all_kernels().reshape(1 + 2 * len(self.pairs), -1)
        flat = flat / jnp.linalg.norm(flat, axis=1, keepdims=True)
        return flat.conj() @ flat.T
