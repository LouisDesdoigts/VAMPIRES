"""Independent internal-source response calibration for the simulator.

VAMPIRES-style empirical linear-Stokes Mueller calibration. Baseline-dependent
response mode is a simulator extension, not the published instrument pipeline.
Calibration uses noiseless known point inputs; no science truth enters the fit.
"""
import copy
import hashlib
import json
import warnings
import numpy as np

OPTICAL_KEYS=('aperture','mask_diameter','mask_rotation','pupil_n','image_n','pixel_scale',
              'ncpa1','ncpa2','mode1','mode2','armOptics','cameraOptics','effects','a','b','ret','herror','pbsangle')
CACHE={}

def signature(p):
    return hashlib.sha256(json.dumps({k:p.get(k) for k in OPTICAL_KEYS},sort_keys=True).encode()).hexdigest()[:16]

def build(p, simulate, masks, wavelength, diameter, dx):
    from nrm_splodge import DirectFourierExtractor
    from nrm_splodge.reduction import MaskGeometry
    shape=p.get('aperture')
    if shape in masks:centres=np.array(masks[shape]['centers_m'])
    elif shape=='interferometer':centres=np.array([[-2.4,-1.3],[2.,-1.5],[-.5,2.4]])
    else:raise ValueError('Internal interferometric calibration requires an NRM aperture.')
    t=np.deg2rad(float(p.get('mask_rotation',0)));centres=centres@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]).T
    g=MaskGeometry(centres,wavelength);ex=DirectFourierExtractor(g.baselines_m/wavelength,dx*wavelength/diameter)
    # Injection upstream of every simulated optic; atmosphere is never calibrated.
    base=copy.deepcopy(p);base.update(atm=0,drift=0,simulation_enabled=False,photon_noise=False,read_noise=0,_propagation_only=True)
    states=np.array([[1,0,0],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1]],float)
    coeff=[];dc=[];image_responses=[]
    for stokes in states:
        result=simulate(dict(base,_calibration_stokes=stokes.tolist()))
        image_responses.append(image_stokes(result['frames']).sum(axis=(-2,-1))/np.sum(result['psf']))
        raw=ex.extract(result['frames']);coeff.append(np.asarray(raw['coefficients']).reshape(16,-1));dc.append(np.asarray(raw['fourier_dc']).reshape(16))
    # Least-squares response from measured calibration exposures, never Jones values.
    basis=np.linalg.pinv(states)
    A=np.einsum('ks,srb->brk',basis,np.asarray(coeff))
    A0=(basis@np.asarray(dc)).T
    # Uniform Mueller response + separately measured scalar transfer for each read.
    transfer=np.divide(A[:,:,0],A0[None,:,0],out=np.zeros_like(A[:,:,0]),where=np.abs(A0[None,:,0])>1e-15)
    uniform=transfer[:,:,None]*A0[None,:,:]
    held=np.array([1,.4*np.cos(.74),.4*np.sin(.74)])
    validation=ex.extract(simulate(dict(base,_calibration_stokes=held.tolist()))['frames'])
    actual=np.asarray(validation['coefficients']).reshape(16,-1).T
    scale=max(np.linalg.norm(actual),1e-30)
    image_matrices=np.einsum('ks,stj->tjk',basis,np.asarray(image_responses))
    entry=dict(key=signature(p),matrix=A,uniform=uniform,dc=A0,image_matrices=image_matrices,
               summary=dict(signature=signature(p),method='Empirical linear-Stokes Mueller response from five known point inputs',
                 wavelength_nm=wavelength*1e9,states=states.tolist(),mueller_rows=A0.tolist(),
                 condition_dc=float(np.linalg.cond(A0)),rank_dc=int(np.linalg.matrix_rank(A0)),
                 condition_baselines=np.linalg.cond(A).tolist(),
                 uniform_validation_relative_error=float(np.linalg.norm(actual-uniform@held)/scale),
                 baseline_validation_relative_error=float(np.linalg.norm(actual-A@held)/scale),
                 calibration_noise='Noiseless calibration exposures; science uncertainties are conditional on this calibration.',
                 scope='Upstream of all simulated optics; atmosphere excluded; source V=0; 750 nm only.'))
    CACHE[entry['key']]=entry
    while len(CACHE)>4:del CACHE[next(iter(CACHE))]
    return entry

def virtual_reads(stokes,dc):
    """Construct ideal analyser visibilities from recovered complex Stokes + DC."""
    reads=np.empty((2,2,2,2,stokes.shape[-1]),complex)
    for q in range(2):
      for h in range(2):
       for f in range(2):
        for c in range(2):
         sign=(-1)**(h+f+c);den=dc[0]+sign*dc[q+1]
         reads[q,h,f,c]=(stokes[0]+sign*stokes[q+1])/den if den>1e-12 else np.nan
    return reads

def apply(entry,mode,ex,g,stack,expected_stack):
    from nrm_splodge.reduction import differential_observables
    if mode not in ('mueller','baseline'):raise ValueError('Unknown calibration method')
    A=entry['uniform'] if mode=='mueller' else entry['matrix']
    cond=np.linalg.cond(A);valid=np.isfinite(cond)&(cond<1e6)&(np.linalg.matrix_rank(A)==3)
    if entry['summary']['rank_dc']<3 or entry['summary']['condition_dc']>=1e6:raise ValueError('Calibration cannot constrain I, Q and U: singular modulation response.')
    inverse=np.linalg.pinv(A,rcond=1e-6);invdc=np.linalg.pinv(entry['dc'],rcond=1e-6)
    def reduce(image):
        raw=ex.extract(image);y=np.asarray(raw['coefficients']).reshape(16,-1).T
        stokes=np.einsum('bkr,br->bk',inverse,y).T;stokes[:,~valid]=np.nan
        dc=invdc@np.asarray(raw['fourier_dc']).reshape(16)
        return differential_observables(virtual_reads(stokes,dc),g),dc
    draws=[reduce(image) for image in stack]
    def combine(items):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            logs=np.log(np.array([x['ratio'] for x in items]));angles=np.deg2rad([x['cp_deg'] for x in items])
            z=np.nanmean(np.exp(1j*angles),axis=0);coherence=abs(z);ratio=np.exp(np.nanmean(logs,axis=0));phase=np.rad2deg(np.angle(z))
            out={k:np.asarray(v).tolist() for k,v in items[0].items()}
            out.update(ratio=ratio.tolist(),cp_deg=np.where(coherence>1e-8,phase,np.nan).tolist(),flags=(~np.isfinite(ratio)).tolist(),closure_flags=((~np.isfinite(phase))|(coherence<=1e-8)).tolist())
            uncertainty=None
            if len(items)>1:
                count=np.isfinite(logs).sum(0);cpcount=np.isfinite(angles).sum(0)
                uncertainty=dict(samples=len(items),log_ratio_sigma=np.where(count>1,np.nanstd(logs,axis=0,ddof=1)/np.sqrt(count),np.nan).tolist(),cp_sigma_deg=np.where((cpcount>1)&(coherence>.5),np.rad2deg(np.sqrt(-2*np.log(np.clip(coherence,1e-15,1))))/np.sqrt(np.maximum(cpcount-1,1)),np.nan).tolist())
        return out,uncertainty
    measured,uncertainty=combine([x[0] for x in draws])
    prediction=combine([reduce(x)[0] for x in expected_stack])[0] if expected_stack is not None else None
    return dict(measured=measured,uncertainty=uncertainty,instrument_prediction=prediction,
                recovered_flux_stokes=np.mean([x[1] for x in draws],axis=0).tolist(),
                summary=dict(entry['summary'],mode=mode,excluded_baselines=int((~valid).sum()),
                             max_condition=float(np.max(cond)),status='applied'))


def image_stokes(frames):
    """I and signed Q/U estimates at each demodulation stage."""
    f=np.asarray(frames)
    sd=f[:,:,0,0]-f[:,:,0,1]
    dd=(sd-(f[:,:,1,0]-f[:,:,1,1]))/2
    dem=np.array([sd[:,0],dd[:,0],(dd[:,0]-dd[:,1])/2])
    intensity=f.sum(axis=3).mean(axis=(0,1,2))
    return np.stack([np.concatenate([intensity[None],d]) for d in dem])


def correct_images(entry,frames,reference,leak):
    """Uniform image-space Mueller correction; no PSF inversion/deconvolution.

    A separate measured 3x3 response is used for each demodulation stage.
    Normalize calibration flux by the ideal finite-field point PSF to retain
    the same flux units as the diffraction reference. Spatial WFE remains.
    """
    matrices=entry['image_matrices'];conditions=np.linalg.cond(matrices)
    valid=(np.linalg.matrix_rank(matrices)==3)&(conditions<1e6)
    inv=np.linalg.pinv(matrices,rcond=1e-6)
    corrected=np.einsum('tij,tjxy->tixy',inv,image_stokes(frames))
    control=np.einsum('tij,tjxy->tixy',inv,image_stokes(leak))
    corrected[~valid]=np.nan;control[~valid]=np.nan
    return dict(stages=corrected.tolist(),residual=(corrected[-1]-np.asarray(reference)).tolist(),
                leakage=control[-1,1:].tolist(),response=matrices.tolist(),correction=inv.tolist(),
                valid=valid.tolist(),condition=conditions.tolist(),
                method='Uniform image-space Mueller correction; each stage has its own measured response. PSF blur and spatial differential aberrations are not removed. False polarization uses the noise-free control at the initial atmosphere.')
