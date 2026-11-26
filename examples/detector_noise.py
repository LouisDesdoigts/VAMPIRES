"""Poisson photoelectrons plus independent Gaussian read noise, in flux units."""
import numpy as np

def configuration(p):
    photons=bool(p.get('photon_noise',False));read=float(p.get('read_noise',0))
    flux=float(p.get('exposure_electrons',1e7));count=int(p.get('noise_samples',32));seed=int(p.get('noise_seed',42))
    if not np.isfinite([flux,read]).all() or flux<=0 or read<0:raise ValueError('Exposure electrons must be positive; read noise must be non-negative.')
    if not 16<=count<=128:raise ValueError('Use 16–128 noise realizations.')
    return dict(photon=photons,read=read,flux=flux,count=count,seed=seed,enabled=photons or read>0)

def draw(expected,cfg,rng):
    electrons=np.maximum(expected,0)*cfg['flux']
    noisy=rng.poisson(electrons).astype(float) if cfg['photon'] else electrons.copy()
    if cfg['read']:noisy+=rng.normal(0,cfg['read'],electrons.shape)
    return noisy/cfg['flux']

def uncertainty(expected,cfg,extractor,geometry,transfer,floor):
    """Parametric Monte Carlo of the known simulation mean, all 16 reads.

    Resample pixels, then repeat extraction, DC normalization and calibration.
    Shared-baseline/triangle dependence is retained within each realization.
    These are marginal uncertainties, not a fitted covariance matrix.
    """
    from nrm_splodge.reduction import differential_observables
    rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],9173]))
    ratios=[];phases=[]
    for _ in range(cfg['count']):
        result=extractor.extract(draw(expected,cfg,rng));dc=np.asarray(result['fourier_dc'])
        with np.errstate(divide='ignore',invalid='ignore'):
            v=np.asarray(result['coefficients'])/dc[...,None]
            support=(dc[...,None]>0)&np.isfinite(v)&(abs(v/transfer)>floor)
        out=differential_observables(np.where(support,v,np.nan),geometry)
        ratios.append(out['ratio']);phases.append(out['cp_deg'])
    ratios=np.asarray(ratios);phases=np.deg2rad(phases)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        logratio=np.log(ratios);valid=np.sum(np.isfinite(logratio),axis=0)
        spread=np.nanstd(logratio,axis=0,ddof=1)
        z=np.nanmean(np.exp(1j*phases),axis=0);resultant=abs(z)
        cp_valid=np.sum(np.isfinite(phases),axis=0)
        cp_sigma=np.rad2deg(np.sqrt(-2*np.log(np.clip(resultant,1e-15,1))))
    minimum=int(np.ceil(.8*cfg['count']))
    return dict(samples=cfg['count'],log_ratio_sigma=np.where(valid>=minimum,spread,np.nan).tolist(),
        cp_sigma_deg=np.where((cp_valid>=minimum)&(resultant>.5),cp_sigma,np.nan).tolist(),
        ratio_valid_samples=valid.tolist(),cp_valid_samples=cp_valid.tolist(),
        method='1σ parametric Monte Carlo from the known noiseless simulation mean; detector noise only. Ratio bars are log-symmetric; CP bars use circular dispersion. Hidden when <80% of draws are valid or phase coherence ≤0.5. No atmospheric ensemble or systematic-error uncertainty.')
