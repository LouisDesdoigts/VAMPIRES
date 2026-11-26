"""Initial noiseless NRM reduction, independent of the fringe extractor.

No averaging over leading axes: exposure/modulator/camera identities survive.
Coordinates are detector (x, y), not yet rotated into East/North sky coordinates.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .direct import DirectFourierExtractor


@dataclass(frozen=True)
class MaskGeometry:
    centres_m: np.ndarray
    wavelength_m: float

    def __post_init__(self):
        c = np.array(self.centres_m, dtype=float, copy=True)
        if c.ndim != 2 or c.shape[1] != 2 or len(c) < 3 or not np.isfinite(c).all():
            raise ValueError('Supply at least three finite (x, y) hole centres.')
        if not np.isfinite(self.wavelength_m) or self.wavelength_m <= 0:
            raise ValueError('Wavelength must be positive and finite.')
        if len(np.unique(c, axis=0)) != len(c):
            raise ValueError('Hole centres must be distinct.')
        c.setflags(write=False)
        object.__setattr__(self, 'centres_m', c)

    @property
    def pairs(self):
        return np.array(list(combinations(range(len(self.centres_m)), 2)))

    @property
    def baselines_m(self):
        a, b = self.pairs.T
        return self.centres_m[b] - self.centres_m[a]

    @property
    def triangles(self):
        lookup = {tuple(p): k for k, p in enumerate(self.pairs)}
        return np.array([(lookup[a,b], lookup[b,c], lookup[a,c])
                         for a,b,c in combinations(range(len(self.centres_m)), 3)])


def observables(visibility, geometry, flags=None):
    """V² and V_ab V_bc conj(V_ac); closure phase in radians.

    All triangles are returned, but they are correlated, not independent data.
    Undefined phases at zero amplitude are flagged separately from valid V²=0.
    """
    v = np.asarray(visibility, complex)
    if v.ndim < 1 or v.shape[-1] != len(geometry.pairs):
        raise ValueError('Last axis must match the geometry baseline order.')
    bad = ~np.isfinite(v)
    if flags is not None:
        bad |= np.broadcast_to(flags, v.shape)
    v = np.where(bad, np.nan + 1j*np.nan, v)
    a,b,c = geometry.triangles.T
    bs = v[...,a] * v[...,b] * v[...,c].conj()
    cp_bad = bad[...,a] | bad[...,b] | bad[...,c] | (abs(bs) == 0) | ~np.isfinite(bs)
    return dict(visibility=v, squared_visibility=abs(v)**2, bispectrum=bs,
                closure_phase_rad=np.where(cp_bad, np.nan, np.angle(bs)),
                flags=bad, closure_flags=cp_bad)


def calibrate_coefficients(coefficients, flux, reference_coefficients,
                           reference_flux, geometry, *, transfer_floor=1e-8):
    """Point-reference calibration of linear complex fringe coefficients.

    V = (C/F) / (C_point/F_point). Fluxes must use the same convention:
    measured detector sums or known incident flux (simulation only). The former
    can bias extended sources if the finite detector loses a different fraction
    of their light. The reference must have matching sampling and extraction.
    This is coherent simulation calibration, not atmospheric phase referencing.
    """
    if not np.isfinite(transfer_floor) or transfer_floor <= 0:
        raise ValueError('transfer_floor must be positive and finite.')
    c, r = np.asarray(coefficients, complex), np.asarray(reference_coefficients, complex)
    f, rf = np.asarray(flux, float)[...,None], np.asarray(reference_flux, float)[...,None]
    with np.errstate(divide='ignore', invalid='ignore'):
        normalized = c / f
        transfer = r / rf
        v = normalized / transfer
    scale = np.max(np.where(np.isfinite(transfer), abs(transfer), 0), axis=-1, keepdims=True)
    bad = (~np.isfinite(transfer) | (abs(transfer) <= transfer_floor*scale)
           | (f <= 0) | ~np.isfinite(f) | (rf <= 0) | ~np.isfinite(rf))
    result = observables(v, geometry, bad)
    result.update(coefficients=c, flux=np.asarray(flux), transfer=transfer)
    return result


def reduce_images(images, reference, geometry, pixel_scale_rad, *, flux=None,
                  reference_flux=None, transfer_floor=1e-8):
    """Direct DFT backend; preserve arbitrary leading axes, including 16 reads.

    Default flux is the detector sum. Origin is (n-1)/2 on both axes, negative
    exponential Fourier convention. Nonfinite frames are flagged, never filled.
    """
    images, reference = np.asarray(images), np.asarray(reference)
    if images.ndim < 2 or reference.ndim < 2 or images.shape[-2:] != reference.shape[-2:]:
        raise ValueError('Science and point reference must share image dimensions.')
    if not np.isfinite(pixel_scale_rad) or pixel_scale_rad <= 0:
        raise ValueError('Pixel scale must be positive and finite, in radians/pixel.')
    ex = DirectFourierExtractor(geometry.baselines_m / geometry.wavelength_m, pixel_scale_rad)
    c = np.asarray(ex.extract(images)['coefficients'])
    r = np.asarray(ex.extract(reference)['coefficients'])
    if flux is None:
        flux = images.sum(axis=(-2,-1))
    if reference_flux is None:
        reference_flux = reference.sum(axis=(-2,-1))
    return calibrate_coefficients(c, flux, r, reference_flux, geometry,
                                  transfer_floor=transfer_floor)


def differential_observables(visibility, geometry, floor=1e-10):
    """Norris et al. 2015 §3, normalized amplitude ratios and CP differences.

    Input shape (2 Q/U, 2 HWP, 2 FLC, 2 camera, baseline). Output tiers
    single (HWP0/FLC A), double (HWP0), triple; each has Q and U.
    No PSF reference is required. CPs are sign-aligned then circularly averaged
    at each tier; incoherent (antipodal) phase pairs are flagged.
    This is a noiseless single exposure per state, not an ensemble estimator.
    """
    v=np.asarray(visibility,complex)
    if v.shape != (2,2,2,2,len(geometry.pairs)):
        raise ValueError('Expected Q/U, HWP, FLC, camera, baseline axes.')
    bad=~np.isfinite(v)|(abs(v)<=floor)
    with np.errstate(divide='ignore',invalid='ignore'):
        logamp=np.where(bad,np.nan,np.log(abs(v)))
    single=logamp[:,:,:,0]-logamp[:,:,:,1]
    double=(single[:,:,0]-single[:,:,1])/2
    triple=(double[:,0]-double[:,1])/2
    ratios=np.exp(np.stack([single[:,0,0],double[:,0],triple]))
    cp=observables(v,geometry)['closure_phase_rad']
    wrap=lambda x:np.angle(np.exp(1j*x))
    cps=wrap(cp[:,:,:,0]-cp[:,:,:,1])
    def circular_pair(a,b):
        # Mean of a and sign-reversed b: equals (a-b)/2 on a consistent
        # local branch, but preserves a true differential phase beyond 90°.
        z=(np.exp(1j*a)+np.exp(-1j*b))/2
        return np.where(abs(z)>1e-8,np.angle(z),np.nan)
    cpd=circular_pair(cps[:,:,0],cps[:,:,1])
    cpt=circular_pair(cpd[:,0],cpd[:,1])
    phases=np.stack([cps[:,0,0],cpd[:,0],cpt])
    # Propagate invalid visibility support into every affected triangle/tier.
    flags=~np.isfinite(ratios)
    a,b,c=geometry.triangles.T
    cpflags=flags[...,a]|flags[...,b]|flags[...,c]|~np.isfinite(phases)
    return dict(ratio=ratios,cp_deg=np.where(cpflags,np.nan,np.rad2deg(phases)),
                flags=flags,closure_flags=cpflags)
