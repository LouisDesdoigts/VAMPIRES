"""Independent continuous-aperture NumPy/SciPy references (no dLux/JAX)."""
import numpy as np
from scipy.special import j1


def aperture_amplitude(x, y, wavelength, size, shape):
    """Unit central amplitude: circle diameter or hexagon flat-to-flat, metres.

    Hexagon uses the divergence-theorem boundary integral, not pupil pixels.
    Its vertices are at angles k*pi/3, matching the reviewed V2/V3 geometry.
    """
    if shape == "circle":
        z = np.pi * size * np.hypot(x, y) / wavelength
        return np.divide(2*j1(z), z, out=np.ones_like(z), where=z != 0)
    if shape != "regular_hexagon":
        raise ValueError(shape)
    kx, ky = 2*np.pi*x/wavelength, 2*np.pi*y/wavelength
    k2 = kx*kx+ky*ky
    radius = size/np.sqrt(3)
    angles = np.arange(6)*np.pi/3
    vertices = radius*np.column_stack((np.cos(angles), np.sin(angles)))
    total = np.zeros_like(kx, dtype=complex)
    for a,b in zip(vertices, np.roll(vertices,-1,axis=0)):
        e=b-a; mid=(a+b)/2
        total += (kx*e[1]-ky*e[0])*np.exp(-1j*(kx*mid[0]+ky*mid[1]))*np.sinc((kx*e[0]+ky*e[1])/(2*np.pi))
    area=np.sqrt(3)/2*size**2
    return np.divide(1j*total, area*k2, out=np.ones_like(total), where=k2>1e-24).real


def source_image(centres, wavelength, size, shape, n, pixel_scale, positions, fluxes):
    """Incoherent sum of truly displaced continuous-aperture PSFs.

    Fluxes sum to the incident source flux; no per-image field-of-view renormalisation.
    """
    axis=(np.arange(n)-(n-1)/2)*pixel_scale
    xx,yy=np.meshgrid(axis,axis)
    image=np.zeros((n,n))
    for (sx,sy),f in zip(positions,fluxes):
        x,y=xx-sx,yy-sy
        envelope=aperture_amplitude(x,y,wavelength,size,shape)
        phasor=sum(np.exp(-2j*np.pi*(cx*x+cy*y)/wavelength) for cx,cy in centres)
        image += f*abs(envelope*phasor)**2
    return image


def visibility(baselines, wavelength, positions, fluxes):
    fluxes=np.asarray(fluxes)
    return np.exp(-2j*np.pi*np.asarray(positions)@baselines.T/wavelength).T@fluxes/fluxes.sum()


def exact_fields(centres, wavelength, size, shape, n, pixel_scale):
    axis=(np.arange(n)-(n-1)/2)*pixel_scale
    xx,yy=np.meshgrid(axis,axis)
    envelope=aperture_amplitude(xx,yy,wavelength,size,shape)
    return np.array([envelope*np.exp(-2j*np.pi*(cx*xx+cy*yy)/wavelength) for cx,cy in centres])
