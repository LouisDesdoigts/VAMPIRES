"""Eight-frame Jones-optics demonstration. Run with the vampires Python environment.

Jones definitions/composition: dLux overhaul. Spatial propagation: unitary NumPy
FFT (Fraunhofer); incoherent extended sources: circular convolution on a padded
field. No detector noise, bandwidth, or claim of an instrument-calibrated model.
"""
from pathlib import Path
import json
import importlib.metadata as metadata
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import dLux as dl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'triple_diff'
N = 128
WAVELENGTH = 750e-9

def ft(a):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))

def conv(a, b):
    # Arrays use an origin at the central pixel; preserve integrated flux.
    return np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(a)) *
                                     np.fft.fft2(np.fft.ifftshift(b))).real)

p = np.arange(N) - N // 2
y, x = np.meshgrid(p, p, indexing='ij')
u, v = x / 22, y / 22
pupil = (u*u + v*v <= 1).astype(float)
pupil /= np.sqrt((pupil*pupil).sum())

def rms_shape(a):
    inside = pupil > 0
    a = a - a[inside].mean()
    return a / np.std(a[inside])

z1 = rms_shape(2*(u*u+v*v)-1)
z2 = rms_shape(u*u-v*v)
z3 = rms_shape(u*(3*(u*u+v*v)-2))
# Phase amplitudes below are in radians at 750 nm; 0.4 rad = 47.7 nm RMS OPD.
common = 0.4*z1 + 0.25*z3
camera = (0.22*z2, -0.16*z3)
ip_phase = 0.3*z2

def gaussian(sx, sy):
    a = np.exp(-0.5*((x/sx)**2+(y/sy)**2))
    return a / a.sum()

# Partially polarized, centro-symmetric source. Independent H/V intensities,
# never a coherent superposition of the two source components.
core = gaussian(0.65, 0.65)
objects = np.array([0.5*(0.8*core+0.2*gaussian(3.5, 1.5)),
                    0.5*(0.8*core+0.2*gaussian(1.5, 3.5))])
source_vis = np.array([np.abs(ft(o))/np.abs(ft(o))[N//2,N//2] for o in objects])
truth = source_vis[0] / source_vis[1]


def simulate(ncp=False, ip=False, changing=False, upstream=False, flc_error=0.):
    frames = np.zeros((2,2,2,N,N))  # HWP, FLC, camera, y, x
    for h in range(2):
        for s in range(2):
            phase = common + (0.13*(2*h+s)*z2 if changing else 0)
            # A spatial differential retarder: H and V have different wavefronts.
            instrument = dl.JonesMatrix(np.stack([
                np.stack([np.exp(1j*ip_phase*(ip or upstream)), np.zeros_like(u)],-1),
                np.stack([np.zeros_like(u),np.exp(-1j*ip_phase*(ip or upstream))],-1)],-2))
            for c in range(2):
                chain = {'hwp': dl.Jones.HalfWavePlate(h*np.pi/4)}
                if upstream:
                    chain = {'instrument': instrument, **chain}
                else:
                    chain['instrument'] = instrument
                chain['flc'] = dl.Jones.Retarder(np.pi+flc_error, s*np.pi/4)
                chain['pbs'] = dl.Jones.LinearPolariser(c*np.pi/2)
                J = np.asarray(dl.JonesChain(chain).evaluate())
                ph = phase + (camera[c] if ncp else 0)
                amp = pupil*np.exp(1j*ph)
                # Incoherent sum over input polarizations; coherent propagation
                # within each input mode, then sum output-component intensities.
                for k in range(2):
                    field = np.moveaxis(J[..., :, k]*amp[...,None], -1, 0)
                    psf = (np.abs(ft(field))**2).sum(axis=0)
                    frames[h,s,c] += conv(objects[k], psf)
                # Stable detector throughput mismatch; normalized vis removes it.
                frames[h,s,c] *= (1.12, 0.91)[c]
    spectra = np.abs(ft(frames))
    vis = spectra / spectra[...,N//2,N//2,None,None]
    with np.errstate(divide='ignore', invalid='ignore'):
        single = vis[0,0,0]/vis[0,0,1]
        D = vis[:,0,0]*vis[:,1,1]/(vis[:,0,1]*vis[:,1,0])
        double = np.sqrt(D[0])
        triple = (D[0]/D[1])**0.25
    return frames, vis, D, np.array([single,double,triple])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cases = {
        'Common changing WFE': dict(changing=True),
        'Stable camera WFE': dict(ncp=True),
        'Downstream polarization WFE': dict(ncp=True,ip=True),
        'Changing WFE + both errors': dict(ncp=True,ip=True,changing=True),
        'Upstream polarization WFE': dict(upstream=True),
        'Imperfect FLC (20 degrees)': dict(ip=True,flc_error=np.deg2rad(20)),
    }
    # A horizontal visibility cut, safely within the pupil OTF support.
    ix = np.arange(N//2+1,N//2+23)
    iy = N//2
    baseline = (ix-N//2)/44
    results = {}
    fig, axes = plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True)
    colors = ['#c26c24','#4185b9','#8b3db5']
    stored = {}
    for ax,(name,kw) in zip(axes.flat,cases.items()):
        frames, vis, D, estimates = simulate(**kw)
        target = truth[iy,ix]
        errors = np.sqrt(np.mean((estimates[:,iy,ix]/target-1)**2,axis=1))
        results[name] = dict(zip(['single_relative_rms','double_relative_rms','triple_relative_rms'],errors.tolist()))
        ax.plot(baseline,target,'k--',label='True |V_H| / |V_V|',lw=2)
        for value,color,label in zip(estimates,colors,['Single','Double','Triple']):
            ax.plot(baseline,value[iy,ix],color=color,label=label)
        ax.set_title(name,fontsize=11)
        ax.grid(alpha=.2)
        if name == 'Downstream polarization WFE':
            stored = dict(frames=frames,visibilities=vis,double_ratios=D,estimates=estimates,truth=truth)
    for ax in axes[1]: ax.set_xlabel('Spatial frequency / pupil cutoff')
    for ax in axes[:,0]: ax.set_ylabel('Polarization visibility-amplitude ratio')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Eight Jones-optics measurements → single, double and triple ratios',fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT/'ratios.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(2,4,figsize=(12,6))
    for h in range(2):
        for s in range(2):
            for c in range(2):
                ax=axes[h,2*s+c]
                im=stored['frames'][h,s,c]
                ax.imshow(np.log10(np.maximum(im,im.max()*1e-5)),cmap='magma',vmin=-5,vmax=-1)
                ax.set_xlim(45,83);ax.set_ylim(45,83)
                ax.set_title(f'HWP {h*45}° · FLC {"AB"[s]} · cam {c+1}',fontsize=10)
                ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('The eight camera images (common logarithmic display scale)')
    fig.tight_layout();fig.savefig(OUT/'eight_frames.png',dpi=160);plt.close(fig)
    provenance = {n:metadata.version(n) for n in ['dLux','jax','numpy','zodiax']}
    provenance['dlux_source']=json.loads(metadata.distribution('dLux').read_text('direct_url.json') or '{}')
    (OUT/'metrics.json').write_text(json.dumps(dict(versions=provenance,results=results),indent=2))
    np.savez_compressed(OUT/'measurements.npz',**stored,objects=objects,baseline=baseline)
    # Physical controls, not comparisons against a duplicate estimator.
    assert results['Common changing WFE']['single_relative_rms'] < 1e-10
    assert results['Stable camera WFE']['double_relative_rms'] < 1e-10
    assert results['Downstream polarization WFE']['triple_relative_rms'] < 1e-10
    assert results['Downstream polarization WFE']['double_relative_rms'] > 1e-3
    assert results['Upstream polarization WFE']['triple_relative_rms'] > 1e-3
    assert results['Changing WFE + both errors']['triple_relative_rms'] > 1e-4
    print(json.dumps(results,indent=2))
    print('All six physical cancellation/residual checks passed.')

if __name__ == '__main__':
    main()
