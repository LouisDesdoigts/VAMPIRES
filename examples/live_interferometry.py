"""Bridge live dLux images to the initial direct-DFT NRM reducer."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from nrm_splodge.reduction import MaskGeometry, reduce_images, observables, differential_observables
from nrm_splodge import DirectFourierExtractor


def analyse(p, masks, frames, source, psf, recovered_i, wavelength, diameter, dx, expected_frames=None, noise_cfg=None,image_stack=None,expected_stack=None,calibration=None):
    shape=p.get('aperture','circle')
    if shape in masks:
        centres=np.array(masks[shape]['centers_m'])
    elif shape=='interferometer':
        centres=np.array([[-2.4,-1.3],[2.,-1.5],[-.5,2.4]])
    else:
        return {'available':False,'message':'Choose a VAMPIRES mask or the three-hole interferometer in Aperture to analyse discrete baselines and closure phases.'}
    theta=np.deg2rad(float(p.get('mask_rotation',0)))
    centres=centres@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]).T
    g=MaskGeometry(centres,wavelength);pitch=dx*wavelength/diameter
    images=np.concatenate([recovered_i[None],frames.reshape(-1,*psf.shape)])
    # Ideal analyser projections at the nominal modulation angles. Instrument
    # errors are deliberately excluded from the truth, so their effects remain.
    ideal=[source[0]];labels=['Recovered total I']
    for q in range(2):
        for h in range(2):
            for f in range(2):
                for c in range(2):
                    ideal.append(.5*(source[0]+(-1)**(h+f+c)*source[q+1]))
                    labels.append(f'{"QU"[q]} {"−" if h else "+"} · FLC {"AB"[f]} · C{c+1}')
    ideal=np.array(ideal)
    measured=reduce_images(images,psf,g,pitch)
    ex=DirectFourierExtractor(g.baselines_m/wavelength,pitch)
    raw=ex.extract(ideal)
    # Source arrays use n//2, whereas detector fields use (n-1)/2.
    shift=(psf.shape[0]//2-(psf.shape[0]-1)/2)*pitch
    phase=np.exp(2j*np.pi*(g.baselines_m/wavelength).sum(axis=1)*shift)
    truth=observables(np.asarray(raw['coefficients'])/np.asarray(raw['fourier_dc'])[...,None]*phase,g)
    # Differential calibration starts with each read's own DC-normalized
    # Fourier coefficients, NOT a transform of the demodulated Stokes images.
    extracted=ex.extract(frames)
    with np.errstate(divide='ignore',invalid='ignore'):
        read_v=np.asarray(extracted['coefficients'])/np.asarray(extracted['fourier_dc'])[...,None]
        read_v=np.where(np.asarray(extracted['fourier_dc'])[...,None]>0,read_v,np.nan)
    # Suppress unstable ratios/CPs at visibility nulls using the measured
    # point-calibrated amplitude, never source truth. The threshold is exposed.
    floor=float(p.get('visibility_floor',.02))
    if not np.isfinite(floor) or not 0<=floor<=.5:raise ValueError('Visibility floor must lie between 0 and 0.5.')
    amplitudes=abs(measured['visibility'][1:]).reshape(read_v.shape)
    rejected_reads=[]
    for q,h,f,c,k in np.argwhere((amplitudes<=floor)|~np.isfinite(amplitudes)|~np.isfinite(read_v)|(abs(read_v)<=1e-10)):
        amp=amplitudes[q,h,f,c,k];raw_amp=abs(read_v[q,h,f,c,k])
        reason='non-finite point-calibrated visibility' if not np.isfinite(amp) else 'below visibility threshold' if amp<=floor else 'undefined or near-zero raw visibility'
        rejected_reads.append(dict(stokes='QU'[q],hwp_deg=float(([0,45],[22.5,67.5])[q][h]),flc='AB'[f],camera=int(c+1),baseline=int(k),holes=(g.pairs[k]+1).tolist(),amplitude=float(amp),raw_amplitude=float(raw_amp),reason=reason))
    read_v=np.where(amplitudes>floor,read_v,np.nan+1j*np.nan)
    differential={}
    for name,v in [('measured',read_v),('truth',truth['visibility'][1:].reshape(read_v.shape))]:
        differential[name]={k:val.tolist() for k,val in differential_observables(v,g).items()}
    instrument=None;errors=None
    if expected_frames is not None:
        noiseless=ex.extract(expected_frames)
        instrument_v=np.asarray(noiseless['coefficients'])/np.asarray(noiseless['fourier_dc'])[...,None]
        instrument={k:v.tolist() for k,v in differential_observables(instrument_v,g).items()}
        if noise_cfg and noise_cfg['enabled']:
            from detector_noise import uncertainty
            ref=ex.extract(psf);transfer=np.asarray(ref['coefficients'])/np.asarray(ref['fourier_dc'])
            errors=uncertainty(expected_frames,noise_cfg,ex,g,transfer,floor)
    if image_stack is not None:
        draws=[]
        for image in image_stack:
            sample=ex.extract(image)
            with np.errstate(divide='ignore',invalid='ignore'):
                v=sample['coefficients']/sample['fourier_dc'][...,None]
                v=np.where(sample['fourier_dc'][...,None]>0,v,np.nan)
            draws.append(differential_observables(v,g))
        ratios=np.asarray([x['ratio'] for x in draws]);angles=np.deg2rad([x['cp_deg'] for x in draws])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            logs=np.log(ratios);counts=np.isfinite(logs).sum(axis=0);cpcounts=np.isfinite(angles).sum(axis=0)
            meanratio=np.exp(np.nanmean(logs,axis=0));z=np.nanmean(np.exp(1j*angles),axis=0)
            meanphase=np.rad2deg(np.angle(z));coherence=abs(z)
            measured_diff=differential['measured']
            measured_diff.update(ratio=meanratio.tolist(),cp_deg=np.where(coherence>1e-8,meanphase,np.nan).tolist(),flags=(~np.isfinite(meanratio)).tolist(),closure_flags=((~np.isfinite(meanphase))|(coherence<=1e-8)).tolist())
            if len(draws)>1:
                errors=dict(samples=len(draws),log_ratio_sigma=np.where(counts>1,np.nanstd(logs,axis=0,ddof=1)/np.sqrt(counts),np.nan).tolist(),cp_sigma_deg=np.where((cpcounts>1)&(coherence>.5),np.rad2deg(np.sqrt(-2*np.log(np.clip(coherence,1e-15,1))))/np.sqrt(np.maximum(cpcounts-1,1)),np.nan).tolist(),method='Standard error across n-images: mean log visibility ratio and circular mean closure phase with finite-sample dispersion correction. Each image is extracted before averaging. Includes detector noise and atmosphere variation when enabled; correlated observables, not independent chi-square terms.')
    if expected_stack is not None:
        predicted=[]
        for frame in expected_stack:
            raw_expected=ex.extract(frame)
            with np.errstate(divide='ignore',invalid='ignore'):
                predicted.append(differential_observables(raw_expected['coefficients']/raw_expected['fourier_dc'][...,None],g))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            instrument['ratio']=np.exp(np.nanmean(np.log([v['ratio'] for v in predicted]),axis=0)).tolist()
            instrument['cp_deg']=np.rad2deg(np.angle(np.nanmean(np.exp(1j*np.deg2rad([v['cp_deg'] for v in predicted])),axis=0))).tolist()
    benchmark=None
    if p.get('source_kind','virgil_gaussian').startswith('virgil_'):
        p=dict(p,source_kind=p.get('source_kind','virgil_gaussian'))
        from virgil_sources import analytic_reads,fit
        av=analytic_reads(p,g)
        benchmark={'engine':'VIRGIL 0.4.1','analytic':{k:v.tolist() for k,v in differential_observables(av,g).items()}}
        if p.get('_fit',False):benchmark['fit']=fit(p,g,frames,psf)
    def pack(result):
        return {k:np.asarray(v).tolist() for k,v in {
            'amplitude':abs(result['visibility']), 'v2':result['squared_visibility'],
            'cp_deg':np.rad2deg(result['closure_phase_rad']),
            'flags':result['flags'],'closure_flags':result['closure_flags']}.items()}
    calibrated=None
    if calibration is not None:
        from instrument_calibration import apply
        calibrated=apply(calibration,p.get('calibration_mode','mueller'),ex,g,image_stack if image_stack is not None else [frames],expected_stack)
    return {'calibrated':calibrated,'available':True,'method':'Direct DFT · ideal point-reference calibration',
            'instrument_prediction':instrument,'uncertainty':errors,'rejected_reads':rejected_reads,'benchmark':benchmark,'visibility_floor':floor,'differential':differential,'labels':labels,'pairs':(g.pairs+1).tolist(),'triangles':g.triangles.tolist(),
            'uv_mlambda':(g.baselines_m/wavelength/1e6).tolist(),
            'length_m':np.linalg.norm(g.baselines_m,axis=1).tolist(),
            'measured':pack(measured),'truth':pack(truth)}
