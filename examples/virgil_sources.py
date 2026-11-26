"""VIRGIL benchmark sources and finite-detector forward model fitting.

VIRGIL supplies source models; this project's Stokes wrapper assigns constant
linear polarization to the companion. MAP uses declared independent Gaussian V² and von Mises closure-phase
likelihoods with bounded uniform priors. Noise scales are assumed, not measured.
"""
import sys
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor/virgil_runtime'))
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve
from scipy.optimize import least_squares
from virgil.models import GaussianDisk, PointSource
from nrm_splodge import DirectFourierExtractor
from nrm_splodge.reduction import differential_observables, observables

KINDS=('virgil_components','virgil_point','virgil_gaussian','virgil_binary','virgil_polarized_binary','virgil_halo','virgil_ring','virgil_arc')
MAS=206264806.24709636

def parameters(p):
    values=[float(p.get(k,d)) for k,d in [('bench_sigma',.5),('bench_x',1.),('bench_y',.5),('bench_fraction',.2),('bench_pol',.4)]]
    if not np.isfinite(values).all():raise ValueError('Benchmark parameters must be finite.')
    if not .05<=values[0]<=2 or not all(-3<=v<=3 for v in values[1:3]) or not .02<=values[3]<=.8 or not 0<=values[4]<=.9:
        raise ValueError('Benchmark size/offset/flux/polarization outside supported range.')
    return np.array(values)

def models(kind, params, unit_mas):
    sigma,x,y,f,pol=params
    width=sigma if kind=='virgil_gaussian' else .15
    primary=GaussianDisk(width*unit_mas)
    companion=GaussianDisk(.15*unit_mas,dra=x*unit_mas,ddec=y*unit_mas)
    return primary,companion

def extended_components(kind, params, unit_mas, angle):
    """Resolved VIRGIL Gaussian mixtures, with physical Stokes weights.

    Ring/arc are 24 overlapping Gaussian components, not native VIRGIL rings.
    Each component has tangential polarization; the central star is unpolarized.
    """
    radius, _, _, fraction, pol = params
    if kind == 'virgil_halo':
        theta=jnp.deg2rad(2*angle)
        return [GaussianDisk(.15*unit_mas),GaussianDisk(radius*unit_mas)], jnp.array([[1-fraction,0,0],[fraction,fraction*pol*jnp.cos(theta),fraction*pol*jnp.sin(theta)]])
    phi=jnp.arange(24)*2*jnp.pi/24+jnp.deg2rad(angle)
    weights=1+.65*jnp.cos(phi-jnp.deg2rad(angle)) if kind=='virgil_arc' else jnp.ones(24)
    weights=fraction*weights/jnp.sum(weights)
    components=[GaussianDisk(.15*unit_mas)]
    stokes_weights=[jnp.array([1-fraction,0.,0.])]
    for k in range(24):
        components.append(GaussianDisk(.22*radius*unit_mas,dra=radius*jnp.cos(phi[k])*unit_mas,ddec=radius*jnp.sin(phi[k])*unit_mas))
        stokes_weights.append(weights[k]*jnp.array([1.,-pol*jnp.cos(2*phi[k]),-pol*jnp.sin(2*phi[k])]))
    return components,jnp.stack(stokes_weights)

def stokes(kind,params,n,dx,unit_mas,angle=30.):
    if kind=='virgil_point':
        return jnp.zeros((3,n,n)).at[0,n//2,n//2].set(1.)
    primary,companion=models(kind,params,unit_mas)
    # VIRGIL renders East left/North up; detector-source coordinates increase
    # with column/row. Use an odd parent grid then crop to source origin n//2.
    nn=n if n%2 else n+1
    render=lambda model:model.render(nn,nn*dx*unit_mas)[::-1,::-1][:n,:n]
    if kind in ('virgil_halo','virgil_ring','virgil_arc'):
        components,weights=extended_components(kind,params,unit_mas,angle)
        images=jnp.stack([render(c) for c in components])
        images=images/jnp.sum(images,axis=(-2,-1),keepdims=True)
        return jnp.einsum('ks,kij->sij',weights,images)
    a,b=render(primary),render(companion)
    a=a/jnp.sum(a);b=b/jnp.sum(b)
    if kind=='virgil_gaussian':return jnp.stack([a,0*a,0*a])
    fraction=params[3];pol=params[4] if kind=='virgil_polarized_binary' else 0.
    theta=jnp.deg2rad(2*angle)
    return jnp.stack([(1-fraction)*a+fraction*b, fraction*pol*b*jnp.cos(theta),fraction*pol*b*jnp.sin(theta)])

COMPOSITE_KEYS=('star_sigma','disk_radius','disk_flux','disk_pol','comp_x','comp_y','comp_flux','comp_pol','comp_sigma')
COMPOSITE_DEFAULTS=(.15,.8,.6,.6,.8,.6,.2,.5,.15)
COMPOSITE_LO=np.array([.02,.05,0,0,-3,-3,0,0,.02])
COMPOSITE_HI=np.array([2,2,5,.99,3,3,5,.99,2])

def composite_parameters(p):
    a=np.array([float(p.get(k,d)) for k,d in zip(COMPOSITE_KEYS,COMPOSITE_DEFAULTS)])
    if not np.isfinite(a).all() or np.any(a<COMPOSITE_LO) or np.any(a>COMPOSITE_HI):raise ValueError('Component parameters outside supported bounds.')
    for key in ('star_angle','disk_angle','disk_pa','comp_angle'):
        if not np.isfinite(float(p.get(key,0))):raise ValueError('Polarization angles must be finite.')
    if not 0<=float(p.get('star_pol',0))<=.99:raise ValueError('Stellar polarization must be between 0 and 0.99.')
    if p.get('star_profile','point') not in ('point','gaussian') or p.get('comp_profile','none') not in ('none','point','gaussian') or p.get('disk_profile','none') not in ('none','halo','ring','arc'):raise ValueError('Unknown component profile.')
    return a

def composite_components(p,params,unit):
    ss,radius,df,dp,x,y,cf,cp,cs=params
    def weight(flux,pol,angle):
        t=jnp.deg2rad(2*angle)
        return flux*jnp.array([1.,pol*jnp.cos(t),pol*jnp.sin(t)])
    point=p.get('star_profile','point')=='point'
    components=[PointSource() if point else GaussianDisk(ss*unit)]
    positions=[(point,0.,0.)]
    weights=[weight(1.,float(p.get('star_pol',0)),float(p.get('star_angle',0)))]
    disk=p.get('disk_profile','none')
    if disk=='halo':
        components.append(GaussianDisk(radius*unit));positions.append((False,0.,0.));weights.append(weight(df,dp,float(p.get('disk_angle',0))))
    elif disk in ('ring','arc'):
        phi=jnp.arange(24)*2*jnp.pi/24+jnp.deg2rad(float(p.get('disk_pa',0)))
        w=1+.65*jnp.cos(phi-jnp.deg2rad(float(p.get('disk_pa',0)))) if disk=='arc' else jnp.ones(24)
        w=df*w/jnp.sum(w)
        for k in range(24):
            xx=radius*jnp.cos(phi[k]);yy=radius*jnp.sin(phi[k])
            components.append(GaussianDisk(.22*radius*unit,dra=xx*unit,ddec=yy*unit));positions.append((False,xx,yy))
            weights.append(weight(w[k],dp,phi[k]*180/jnp.pi+90+float(p.get('disk_angle',0))))
    if p.get('comp_profile','none')!='none':
        point=p.get('comp_profile')=='point'
        components.append(PointSource(dra=x*unit,ddec=y*unit) if point else GaussianDisk(cs*unit,dra=x*unit,ddec=y*unit))
        positions.append((point,x,y));weights.append(weight(cf,cp,float(p.get('comp_angle',30))))
    weights=jnp.stack(weights);weights=weights/jnp.sum(weights[:,0])
    return components,positions,weights

def composite_stokes(p,params,n,dx,unit):
    components,positions,weights=composite_components(p,params,unit)
    images=[];nn=n if n%2 else n+1
    for model,(point,x,y) in zip(components,positions):
        if point:
            # Unresolved points: exact central delta, linear deposition off-grid.
            # VIRGIL PointSource.render uses a Gaussian display kernel, bypass it.
            px=n//2+x/dx;py=n//2+y/dx;ix=jnp.floor(px).astype(int);iy=jnp.floor(py).astype(int)
            fx=px-ix;fy=py-iy;im=jnp.zeros((n,n))
            for ox,oy,w in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
                im=im.at[iy+oy,ix+ox].add(w,mode='drop')
        else:im=model.render(nn,nn*dx*unit)[::-1,::-1][:n,:n]
        images.append(im/jnp.maximum(jnp.sum(im),1e-30))
    return jnp.einsum('ks,kij->sij',weights,jnp.stack(images))

def source(p,n,dx,wavelength,diameter):
    kind=p.get('source_kind','virgil_gaussian');
    if kind not in KINDS:raise ValueError('Only VIRGIL sources are supported.')
    if kind=='virgil_components':return np.asarray(composite_stokes(p,composite_parameters(p),n,dx,wavelength/diameter*MAS))
    angle=float(p.get('bench_angle',30))
    if not np.isfinite(angle):raise ValueError('Polarization angle must be finite.')
    return np.asarray(stokes(kind,parameters(p),n,dx,wavelength/diameter*MAS,angle))

def analytic_reads(p,g):
    """Independent continuous VIRGIL visibilities, before detector cropping."""
    kind=p['source_kind'];params=parameters(p);a,b=models(kind,params,750e-9/8*MAS)
    u,v=g.baselines_m.T
    if kind=='virgil_point':a=PointSource()
    va=np.asarray(a.model(u,v,g.wavelength_m));vb=np.asarray(b.model(u,v,g.wavelength_m))
    f=params[3] if 'binary' in kind else 0.;pol=params[4] if kind=='virgil_polarized_binary' else 0.
    theta=np.deg2rad(2*float(p.get('bench_angle',30)))
    I=(1-f)*va+f*vb;P=[f*pol*np.cos(theta)*vb,f*pol*np.sin(theta)*vb]
    P0=[f*pol*np.cos(theta),f*pol*np.sin(theta)]
    if kind in ('virgil_halo','virgil_ring','virgil_arc'):
        components,weights=extended_components(kind,params,750e-9/8*MAS,float(p.get('bench_angle',30)))
        weights=np.asarray(weights)
        vis=np.stack([np.asarray(c.model(u,v,g.wavelength_m)) for c in components])
        S=weights.T@vis
        I=S[0];P=S[1:];P0=weights.sum(axis=0)[1:]
    if kind=='virgil_components':
        components,_,weights=composite_components(p,composite_parameters(p),g.wavelength_m/8*MAS)
        weights=np.asarray(weights);vis=np.stack([np.asarray(c.model(u,v,g.wavelength_m)) for c in components]);S=weights.T@vis
        I=S[0];P=S[1:];P0=weights.sum(axis=0)[1:]
    result=np.empty((2,2,2,2,len(u)),complex)
    for q,h,s,c in np.ndindex(2,2,2,2):
        sign=(-1)**(h+s+c);result[q,h,s,c]=(I+sign*P[q])/(1+sign*P0[q])
    return result


def fit(p,g,frames,psf):
    kind=p['source_kind'];n=psf.shape[0];dx=float(p.get('pixel_scale',.25));unit=g.wavelength_m/8*MAS
    angle=float(p.get('bench_angle',30));ex=DirectFourierExtractor(g.baselines_m/g.wavelength_m,dx*g.wavelength_m/8)
    observed=np.asarray(ex.extract(frames)['coefficients'])/np.asarray(ex.extract(frames)['fourier_dc'])[...,None]
    ref=ex.extract(psf);transfer=np.asarray(ref['coefficients'])/np.asarray(ref['fourier_dc'])
    # Use squared amplitudes and bispectrum phasors of all reads. This retains
    # unpolarized geometry information that differential-only data discard.
    observed=observed/transfer
    tri=g.triangles
    # Independent closure set: triangles anchored at station 0.
    keep=np.array([0 in set(g.pairs[t].ravel()) and len(set(g.pairs[t].ravel()))==3 for t in tri])
    tri=tri[keep]
    floor=float(p.get('visibility_floor',.02))
    good=np.isfinite(observed)&(abs(observed)>floor)&np.isfinite(transfer)&(abs(transfer)>1e-8)
    cp_good=np.all(good[...,tri],axis=-1)
    if good.sum()<10:raise ValueError('Too few usable visibilities to fit this benchmark.')
    if cp_good.sum()==0:raise ValueError('No usable closure triangles for this fit.')
    sigma_v2=float(p.get('fit_sigma_v2',.01));sigma_cp=np.deg2rad(float(p.get('fit_sigma_cp_deg',1.)))
    if not np.isfinite([sigma_v2,sigma_cp]).all() or min(sigma_v2,sigma_cp)<=0:raise ValueError('MAP likelihood scales must be positive and finite.')
    def feature(v):
        bs=v[...,tri[:,0]]*v[...,tri[:,1]]*v[...,tri[:,2]].conj()
        phase=bs/jnp.maximum(abs(bs),1e-20)
        return jnp.concatenate([(abs(v)**2)[good]/sigma_v2,phase.real[cp_good]/sigma_cp,phase.imag[cp_good]/sigma_cp])
    target=feature(jnp.asarray(observed));psfj=jnp.asarray(psf);transferj=jnp.asarray(transfer)
    def predict(params):
        S=composite_stokes(p,params,n,dx,unit) if kind=='virgil_components' else stokes(kind,params,n,dx,unit,angle)
        def blur(im):return fftconvolve(im,psfj,mode='full')[n//2:n//2+n,n//2:n//2+n]
        blurred=jax.vmap(blur)(S)
        k=ex.extract(blurred);C=k['coefficients'];F=k['fourier_dc']
        reads=[]
        for q,h,s,c in np.ndindex(2,2,2,2):
            sign=(-1)**(h+s+c);reads.append((C[0]+sign*C[q+1])/(F[0]+sign*F[q+1])/transferj)
        return jnp.stack(reads).reshape(2,2,2,2,-1)
    # Start from fixed guesses, never the injected geometry. Unfitted entries
    # are declared fixed (component size .15 λ/D and companion pol angle).
    base=np.array([.5,1.,.5,.2,.4]);indices=[0] if kind=='virgil_gaussian' else ([1,2,3,4] if kind=='virgil_polarized_binary' else [1,2,3])
    if kind in ('virgil_halo','virgil_ring','virgil_arc'):indices=[0,3,4]
    if kind=='virgil_point':indices=[]
    if kind=='virgil_components':
        composite_parameters(p)
        base=np.array(COMPOSITE_DEFAULTS);indices=[]
        if p.get('star_profile','point')=='gaussian':indices+=[0]
        if p.get('disk_profile','none')!='none':indices+=[1,2,3]
        if p.get('comp_profile','none')!='none':indices+=[4,5,6,7]
        if p.get('comp_profile')=='gaussian':indices+=[8]
    inds=jnp.asarray(indices,dtype=int)
    def residual(x):return feature(predict(jnp.asarray(base).at[inds].set(x)))-target
    fn=jax.jit(residual);jac=jax.jit(jax.jacfwd(residual))
    lo=np.array([.05,-3,-3,.02,0]);hi=np.array([2,3,3,.8,.9])
    if kind=='virgil_components':lo=COMPOSITE_LO;hi=COMPOSITE_HI
    trials=[]
    if indices:
        starts=[base.copy()]
        if kind in ('virgil_halo','virgil_ring','virgil_arc'):
            for radius in (.9,1.5):
                b=base.copy();b[0]=radius;starts.append(b)
        if kind=='virgil_components':
            for x,y in [(-1,.5),(1,-.5),(-1,-.5)]:
                b=base.copy();b[4:6]=x,y;starts.append(b)
            if p.get('disk_profile','none')!='none':
                # Cover resolved, disk-dominated sources as well as compact ones.
                # These fixed guesses do not use the injected fit parameters.
                for radius,flux,pol in [(1.3,2.,.7),(1.9,4.,.9)]:
                    for x,y in [(1,.5),(1,-.5),(-1,.5),(-1,-.5)]:
                        b=base.copy();b[1:4]=radius,flux,pol;b[4:6]=x,y;b[6]=1.;starts.append(b)
        if 'binary' in kind:
            for x,y in [(-1,.5),(1,-.5),(-1,-.5),(2,1),(-2,-1)]:
                b=base.copy();b[1:3]=x,y;starts.append(b)
        for start in starts:
            trials.append(least_squares(lambda x:np.asarray(fn(x)),start[indices],jac=lambda x:np.asarray(jac(x)),bounds=(lo[indices],hi[indices]),max_nfev=160,x_scale='jac'))
            if np.sqrt(np.mean(trials[-1].fun**2))<1e-6:break
        best=min(trials,key=lambda r:np.sum(r.fun**2));params=base.copy();params[indices]=best.x
        success=bool(best.success);rms=float(np.sqrt(np.mean(best.fun**2)))
    else:
        params=base;success=True;rms=float(np.sqrt(np.mean(np.asarray(fn(np.array([])))**2)))
    fitted=np.asarray(predict(params));diff=differential_observables(fitted,g)
    ordinary=observables(fitted.reshape(16,-1),g)
    fitted_stokes=np.asarray(composite_stokes(p,params,n,dx,unit) if kind=='virgil_components' else stokes(kind,params,n,dx,unit,angle))
    injected=source(p,n,dx,g.wavelength_m,8)
    obs_diff=differential_observables(observed,g)
    ratio_residual=obs_diff['ratio']-diff['ratio']
    cp_residual=(obs_diff['cp_deg']-diff['cp_deg']+180)%360-180
    def cp(v):return np.angle(v[...,tri[:,0]]*v[...,tri[:,1]]*v[...,tri[:,2]].conj())
    v2res=(abs(observed)**2-abs(fitted)**2)[good]
    cpres=np.angle(np.exp(1j*(cp(observed)-cp(fitted))))[cp_good]
    names=['sigma_lambda_D','x_lambda_D','y_lambda_D','companion_fraction','companion_polarization']
    if kind in ('virgil_halo','virgil_ring','virgil_arc'):
        names[0]='radius_lambda_D' if kind!='virgil_halo' else 'sigma_lambda_D'
        names[3:]=['extended_fraction','extended_polarization']
    if kind=='virgil_components':names=list(COMPOSITE_KEYS)
    return {'engine':'VIRGIL 0.4.1 parametric MAP · bounded multistart optimization · ideal-PSF forward model',
            'success':success,'optimizer_message':str(best.message) if indices else 'No free parameters','evaluations':sum(t.nfev for t in trials),'objective_rms':rms,'starts':len(trials),'parameters':{names[i]:float(params[i]) for i in indices},
            'ordinary':{'v2':ordinary['squared_visibility'].tolist(),'cp_deg':np.rad2deg(ordinary['closure_phase_rad']).tolist()},
            'stokes':fitted_stokes.tolist(),'source_residual':(fitted_stokes-injected).tolist(),
            'map':{'sigma_v2':sigma_v2,'sigma_cp_deg':float(np.rad2deg(sigma_cp)),'negative_log_posterior_relative':float(.5*len(target)*rms*rms),'v2_rms':float(np.sqrt(np.mean(v2res**2))),'cp_rms_deg':float(np.rad2deg(np.sqrt(np.mean(cpres**2)))),'prior_bounds':{names[i]:[float(lo[i]),float(hi[i])] for i in indices}},
            'ratio_residual':ratio_residual.tolist(),'cp_residual_deg':cp_residual.tolist(),
            'differential':{k:v.tolist() for k,v in diff.items()},
            'note':'Parametric MAP reconstruction within the selected VIRGIL family, not a free-pixel reconstruction. Gaussian V² likelihood and von Mises closure-phase likelihood (concentration = 1 / phase-scale² in radians); bounded uniform priors, so MAP equals bounded maximum likelihood. Assumed independent errors; scales are user-specified, not inferred from this noiseless simulator. Fits all reads with station-0 closure triangles; remaining correlations ignored. Binary component σ=0.15 λ/D; extended models fit size, flux fraction and polarization. Ring/arc use 24 overlapping VIRGIL Gaussians with width 0.22 × radius and tangential Stokes weights. Arc brightness asymmetry 0.65 and orientation/polarization angle fixed. Component mode fits enabled sizes, disk/companion flux ratios and polarization degrees; stellar polarization and all polarization angles are fixed configuration inputs. Off-grid point previews use linear pixel deposition; analytic points are exact. Aberrations not fitted; no posterior uncertainty estimate.'}
