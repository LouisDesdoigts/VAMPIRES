"""Reduce saved injection images with pinned AMICAL core and direct DFT.

Run from workspace: PYTHONPATH=src python examples/reduce_interferometry.py
"""
from pathlib import Path
import json
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
from nrm_splodge.reduction import MaskGeometry, reduce_images, calibrate_coefficients
from amical_recovery_adapter import extract, SHA

ROOT=Path(__file__).resolve().parents[1]

def reduce_amical(images, reference, geometry, pixel_scale_rad, hole_size_m,
                  *, flux=None, reference_flux=None):
    """Reuse existing pinned AMICAL core; keep leading exposure/state axes.

    This backend currently requires even square images. Upstream crops odd
    images, so reject those explicitly rather than silently changing the field.
    Uses the adapter's physical half-pixel origin and baseline conjugation.
    """
    images, reference=np.asarray(images),np.asarray(reference)
    n=images.shape[-1]
    if images.shape[-2:] != (n,n) or n%2 or reference.shape != (n,n):
        raise ValueError('AMICAL adapter requires even square images and one matching point reference; direct DFT supports odd images.')
    batch=np.concatenate([reference[None],images.reshape(-1,n,n)])
    raw=extract(batch,geometry.centres_m,geometry.wavelength_m,pixel_scale_rad,hole_size_m)
    # Match by station identities, never assume upstream ordering.
    lookup={tuple(pair):i for i,pair in enumerate(raw['pairs'])}
    order=[lookup[tuple(pair)] for pair in geometry.pairs]
    c=raw['aligned'][:,order]
    if flux is None: flux=images.sum(axis=(-2,-1))
    if reference_flux is None: reference_flux=reference.sum()
    result=calibrate_coefficients(c[1:].reshape(images.shape[:-2]+(-1,)),flux,c[0],reference_flux,geometry)
    result['amical_commit']=SHA
    return result

def main():
    path=ROOT/'outputs/injection_recoveries/vampires_7h'
    data=np.load(path/'recovery.npz');meta=json.loads((path/'metrics.json').read_text())
    g=MaskGeometry(meta['geometry']['centers_m'],meta['wavelength_m'])
    images=data['cube'];ref=images[0]
    pitch=meta['pixel_scale_mas']*np.pi/(180*3600*1000)
    # These simulation fixtures have known incident flux; do not replace it
    # with detector sums when comparing to the original analytical benchmark.
    flux=np.array([sum(c['fluxes']) for c in meta['cases']])
    results={
        'direct':reduce_images(images,ref,g,pitch,flux=flux,reference_flux=flux[0]),
        'amical':reduce_amical(images,ref,g,pitch,meta['shape_size_m'],flux=flux,reference_flux=flux[0])}
    dest=ROOT/'outputs/interferometric_reduction';dest.mkdir(exist_ok=True)
    arrays={'pairs':g.pairs,'baselines_m':g.baselines_m,'triangles':g.triangles}
    report={'amical_commit':SHA,'normalization':'Known incident flux and centred point reference; noiseless simulation only.','methods':{}}
    for name,r in results.items():
        arrays.update({name+'_'+k:v for k,v in r.items() if isinstance(v,np.ndarray)})
        # Reproduces previously independently reviewed extraction benchmark.
        old=data['amical'] if name=='amical' else None
        if old is not None: np.testing.assert_allclose(r['visibility'],old,atol=2e-12,rtol=0)
        report['methods'][name]={'frames':len(images),'flagged_baselines':int(r['flags'].sum()),
            'rms_complex_error_vs_analytic_truth':float(np.sqrt(np.mean(abs(r['visibility']-data['truth'])**2)))}
    np.savez(dest/'observables.npz',**arrays)
    (dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
