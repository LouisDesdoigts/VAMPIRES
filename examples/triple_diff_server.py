"""Local 2D dLux polarimetry explorer; start with the vampires Python environment."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import argparse, json, threading, time, importlib.metadata
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import dLux as dl
import dLux.utils as du
from scipy.signal import fftconvolve
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_interferometry import analyse as analyse_interferometry
from detector_noise import configuration as noise_configuration, draw as draw_noise

ROOT=Path(__file__).resolve().parents[1]/'outputs/triple_diff/explorer'
N=256; M=65; WAVE=750e-9; DIAM=8.; DX=.25
PG=du.Grid(n=N,diam=DIAM*1.1,unit='m')
IG=du.Grid(n=M,d=DX*WAVE/DIAM,unit='rad')
PROP=du.Propagator(IG)
LOCK=threading.Lock()
MASKS={g['id']:g for g in json.loads((ROOT.parents[2]/'outputs/geometry_review/geometries.json').read_text())['geometries'] if g['id'] in ['vampires_7h','vampires_9h','vampires_18hNudged']}

def number(p,k,default,lo,hi):
    v=float(p.get(k,default))
    if not np.isfinite(v) or not lo<=v<=hi: raise ValueError(f'{k} must be between {lo} and {hi}')
    return v

@jax.jit
def propagate(fields):
    def one(a):
        return dl.Wavefront(WAVE,grid=PG,phasor=a).propagate(PROP).phasor
    return jax.vmap(one)(fields)

coords=np.asarray(PG.coordinates)
xx,yy=coords[0]/(DIAM/2),coords[1]/(DIAM/2)
r=np.hypot(xx,yy)
MODE_IDS={'defocus':4,'astigmatism':6,'coma':8,'spherical':11}
Z={name:np.asarray(du.zernike(j,jnp.asarray(coords),diameter=DIAM)) for name,j in MODE_IDS.items()}

def norm(a,mask):
    if not np.any(mask):return np.zeros_like(a)
    b=a-a[mask].mean();return b/max(b[mask].std(),1e-20)

def pupil(shape,diameter=.8,rotation=0):
    a=np.asarray(du.Circle(DIAM,edge=1)(PG))
    if shape=='annulus':a=a*(r>.3)
    elif shape=='spiders':a=a*(r>.3)*(np.abs(xx)>.025)*(np.abs(yy)>.025)
    elif shape in MASKS:
        geometry=MASKS[shape];centers=np.asarray(geometry['centers_m'])
        theta=np.deg2rad(rotation);R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        centers=centers@R.T;radius=geometry['hole_diameter_m']/2
        # Four-by-four subpixel coverage for the small circular hole edges.
        holes=np.zeros((N,N));pitch=DIAM*1.1/N
        for dx in (np.arange(4)+.5)/4-.5:
            for dy in (np.arange(4)+.5)/4-.5:
                holes+=sum((np.hypot(coords[0]+dx*pitch-x,coords[1]+dy*pitch-y)<=radius).astype(float) for x,y in centers)/16
        a=a*np.clip(holes,0,1)
    elif shape=='interferometer':
        # Synthetic scalene triangle: three distinct baselines; meters.
        centers=np.array([[-2.4,-1.3],[2.0,-1.5],[-.5,2.4]])
        theta=np.deg2rad(rotation);R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        centers=centers@R.T
        holes=sum((np.hypot(coords[0]-x,coords[1]-y)<=diameter/2).astype(float) for x,y in centers)
        a=a*np.clip(holes,0,1)
    elif shape!='circle':raise ValueError('Unknown aperture')
    return a/max(np.sqrt((a*a).sum()),1e-30)

def screen(seed,mask):
    rng=np.random.default_rng(seed);freq=np.fft.fftfreq(N);fx,fy=np.meshgrid(freq,freq)
    # Real, finite-outer-scale von Karman-like screen; RMS is specified directly.
    spectrum=(fx*fx+fy*fy+(1/(20*N/48))**2)**(-11/12)
    return norm(np.fft.ifft2(np.fft.fft2(rng.normal(size=(N,N)))*spectrum).real,mask)

axis=(np.arange(M)-M//2)*DX
sx,sy=np.meshgrid(axis,axis)
def source(p):
    if '_calibration_stokes' in p:
        stokes=np.asarray(p['_calibration_stokes'],float)
        if stokes.shape!=(3,) or stokes[0]<np.linalg.norm(stokes[1:])-1e-12:raise ValueError('Invalid calibration Stokes state')
        image=np.zeros((3,M,M));image[:,M//2,M//2]=stokes;return image
    from virgil_sources import source as virgil_source
    return virgil_source(p,M,DX,WAVE,DIAM)

def convolve(a,b):
    # Source zero is at index M//2; explicit cropping also handles even arrays.
    full=fftconvolve(a,b,mode='full');start=a.shape[0]//2
    return full[start:start+b.shape[0],start:start+b.shape[1]]

def responses(J,amp,opd):
    fields=np.moveaxis(J,(-2,-1),(0,1))*amp*np.exp(2j*np.pi*opd/WAVE)
    E=np.asarray(propagate(jnp.asarray(fields.reshape(4,N,N)))).reshape(2,2,M,M)
    a,b=E[:,0],E[:,1]
    px=(abs(a)**2).sum(0);py=(abs(b)**2).sum(0)
    cross=2*(a*b.conj()).real.sum(0)
    return np.array([px+py,px-py,cross])*.5

class InsertedOptic:
    """One pupil-plane optic with independently enabled Jones components.

    Seeded common/differential Zernike screens precede a linear diattenuator
    and a retarder with independent axes. Legacy flat settings remain accepted.
    """
    def __init__(self, settings):
        e=dict(settings)
        self.components=e.get("components")
        # Accept saved configurations from the earlier type/amount API.
        legacy={'polarizer':'loss','retarder':'retardance','wavefront':'opd','polarized':'differential'}
        if 'type' in e:
            if e['type'] not in legacy:raise ValueError('Unknown optic type')
            e.setdefault(legacy[e['type']],e.get('amount',.2 if e['type']=='polarizer' else 30))
        self.angle=np.deg2rad(number(e,'angle',0,-90,90))
        self.loss=number(e,'loss',0,0,1)
        self.retardance=np.deg2rad(number(e,'retardance',0,-180,180))
        self.opd=number(e,'opd',0,-200,200)
        self.differential=number(e,'differential',0,-200,200)
        self.mode=e.get('mode','defocus')
        if self.mode not in Z:raise ValueError('Unknown Zernike mode')

    def wavefronts(self,mask):
        if self.components is None:return self.opd*norm(Z[self.mode],mask),self.differential*norm(Z[self.mode],mask)
        common=np.zeros(mask.shape); differential=np.zeros(mask.shape)
        for name in ('zernikes','differential'):
            cfg=self.components.get(name,{})
            if not cfg.get('enabled',False):continue
            count=int(number(cfg,'count',8,1,25));start=int(number(cfg,'start',4,2,11))
            std=number(cfg,'std',20,0,200);amplitude=number(cfg,'amplitude',1,-3,3)
            seed=int(number(cfg,'seed',1,0,9999))
            coefficients=np.random.default_rng(seed).normal(size=count)*std*amplitude
            if 'coefficient' in cfg and count==1:coefficients[0]=number(cfg,'coefficient',0,-200,200)*amplitude
            wave=sum(c*norm(np.asarray(du.zernike(start+i,jnp.asarray(coords),diameter=DIAM)),mask) for i,c in enumerate(coefficients))
            if name=='zernikes':common=wave
            else:differential=wave
        return common,differential

    def uniform_jones(self):
        # Scalar OPD commutes with these spatially uniform polarization optics.
        if self.components is None:
            angle=self.angle;loss=self.loss;ret=self.retardance;ret_angle=angle
        else:
            pol=self.components.get('polarizer',{});retarder=self.components.get('retarder',{})
            angle=np.deg2rad(number(pol,'angle',0,-90,90));loss=number(pol,'loss',1,0,1) if pol.get('enabled') else 0
            ret=np.deg2rad(number(retarder,'retardance',180,-180,180)) if retarder.get('enabled') else 0
            ret_angle=np.deg2rad(number(retarder,'angle',0,-90,90))
        R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        return dl.JonesMatrix(np.asarray(dl.Jones.Retarder(ret,ret_angle).evaluate())@(R@np.diag([1,np.sqrt(1-loss)])@R.T))

    def jones(self,mask):
        if self.components is not None:
            layers={};common,differential=self.wavefronts(mask)
            phase=2*np.pi*1e-9/WAVE
            if np.any(differential):
                angle=np.deg2rad(number(self.components['differential'],'angle',0,-90,90))
                layers['differential']=dl.JonesMatrix(np.asarray(dl.Jones.Retarder(-2*phase*differential,angle).evaluate())*np.exp(1j*phase*differential)[...,None,None])
            cfg=self.components.get('polarizer',{})
            if cfg.get('enabled',False):
                angle=np.deg2rad(number(cfg,'angle',0,-90,90));loss=number(cfg,'loss',1,0,1)
                R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                layers['polarizer']=dl.JonesMatrix(R@np.diag([1,np.sqrt(1-loss)])@R.T)
            cfg=self.components.get('retarder',{})
            if cfg.get('enabled',False):layers['retarder']=dl.Jones.Retarder(np.deg2rad(number(cfg,'retardance',180,-180,180)),np.deg2rad(number(cfg,'angle',0,-90,90)))
            J=np.asarray(dl.JonesChain(layers).evaluate()) if layers else np.eye(2)
            return dl.JonesMatrix(J*np.exp(1j*phase*common)[...,None,None])
        basis=2*np.pi*1e-9*norm(Z[self.mode],mask)/WAVE
        phase=self.differential*basis
        R=np.array([[np.cos(self.angle),-np.sin(self.angle)],[np.sin(self.angle),np.cos(self.angle)]])
        attenuation=dl.JonesMatrix(R@np.diag([1,np.sqrt(1-self.loss)])@R.T)
        retardance=dl.Jones.Retarder(self.retardance-2*phase,self.angle)
        J=np.asarray(dl.JonesChain({'attenuation':attenuation,'retardance':retardance}).evaluate())
        return dl.JonesMatrix(J*np.exp(1j*(self.opd*basis+phase))[...,None,None])

def optic(e,mask):return InsertedOptic(e).jones(mask)

def configure_sampling(p):
    global N,M,DX,PG,IG,PROP,coords,xx,yy,r,Z,axis,sx,sy
    n=float(p.get('pupil_n',256));m=float(p.get('image_n',65))
    if not n.is_integer() or not m.is_integer() or not 1<=n<=1024 or not 1<=m<=1024:raise ValueError('Enter whole pixels: aperture 1–1024; detector 1–1024')
    n,m=int(n),int(m)
    dx=float(p.get('pixel_scale',.25))
    if not np.isfinite(dx) or dx<=0:raise ValueError('Pixel scale must be a positive finite number')
    if (n,m,dx)==(N,M,DX):return
    N,M,DX=n,m,dx;PG=du.Grid(n=N,diam=DIAM*1.1,unit='m');IG=du.Grid(n=M,d=DX*WAVE/DIAM,unit='rad');PROP=du.Propagator(IG)
    coords=np.asarray(PG.coordinates);xx,yy=coords[0]/(DIAM/2),coords[1]/(DIAM/2);r=np.hypot(xx,yy)
    Z={name:np.asarray(du.zernike(j,jnp.asarray(coords),diameter=DIAM)) for name,j in MODE_IDS.items()}
    axis=(np.arange(M)-M//2)*DX;sx,sy=np.meshgrid(axis,axis)
    propagate.clear_cache()

def compile_configuration(p):
    configure_sampling(p)
    begin=time.time()
    # Warm both field batches used by responses() and the ideal PSF.
    for batch in (4,1):
        propagate(jnp.zeros((batch,N,N),dtype=jnp.complex128)).block_until_ready()
    return {'pupil_n':N,'n':M,'dx':DX,'seconds':round(time.time()-begin,3)}

def simulate(p):
    configure_sampling(p)
    begin=time.time();amp=pupil(p.get('aperture','circle'),number(p,'mask_diameter',.8,.5,1.2),number(p,'mask_rotation',0,-180,180));mask=amp>0;S=source(p)
    atm=number(p,'atm',30,0,200);drift=number(p,'drift',0,0,1);seed=int(number(p,'seed',1,0,9999))
    common=screen(seed,mask)
    ncpa=[]
    camera_settings=p.get("armOptics",p.get("cameraOptics"))
    if camera_settings is not None and (not isinstance(camera_settings,list) or len(camera_settings)!=2):raise ValueError("Two camera optics required")
    camera_ops=[InsertedOptic(e) for e in camera_settings] if camera_settings is not None else None
    for c in range(2):
        mode=p.get(f'mode{c+1}','defocus' if c==0 else 'astigmatism')
        if mode not in Z:raise ValueError('Unknown Zernike mode')
        ncpa.append(camera_ops[c].wavefronts(mask)[0] if camera_ops else number(p,f'ncpa{c+1}',20 if c==0 else -15,-200,200)*norm(Z[mode],mask))
    flca=number(p,'a',0,-90,90);flcb=number(p,'b',45,-45,135);ret=number(p,'ret',180,90,270)
    herror=number(p,'herror',0,-10,10)
    pbsangle=number(p,'pbsangle',0,-45,45)
    effects=p.get('effects',[])
    if not isinstance(effects,list) or len(effects)>5:raise ValueError('At most five nuisance optics')
    effect_objects=[InsertedOptic(e) for e in effects]
    effect_waves=[o.wavefronts(mask) for o in effect_objects]
    arm_waves=[o.wavefronts(mask) for o in camera_ops] if camera_ops else []
    fast=not p.get('_force_vector',False) and not any(np.any(diff) for _,diff in effect_waves+arm_waves)
    ops=[(e.get('stage','middle'),o.uniform_jones() if fast else o.jones(mask)) for e,o in zip(effects,effect_objects)]
    if any(stage not in ['upstream','middle','late','cam1','cam2'] for stage,_ in ops):raise ValueError('Unknown stage')
    camera_jones=[o.uniform_jones() if fast else o.jones(mask) for o in camera_ops] if camera_ops else None
    scalar_opd=[ncpa[c].copy() for c in range(2)]
    for e,(wave,_) in zip(effects,effect_waves):
        for c in range(2):
            if e.get('stage','middle') in ('upstream','middle','late',f'cam{c+1}'):scalar_opd[c]+=wave
    spatial_cache={};propagation_count=0
    frames=np.empty((2,2,2,2,M,M));leak=frames.copy();atmos=[]
    for component in range(2):
      for h in range(2):
       for f in range(2):
        t=component*4+h*2+f
        phase_nm=atm*(np.sqrt(1-drift**2)*common+drift*screen(seed+100+t,mask))
        atmos.append(np.where(r<=1,phase_nm,np.nan))
        for c in range(2):
            layers={}
            def stage(where):
                for k,(place,element) in enumerate(ops):
                    if place==where:layers[f'nuisance{k}']=element
            stage('upstream');layers['hwp']=dl.Jones.HalfWavePlate(np.deg2rad(component*22.5+h*(45+herror)))
            stage('middle');layers['flc']=dl.Jones.Retarder(np.deg2rad(ret),np.deg2rad(flcb if f else flca))
            stage('late');layers['pbs']=dl.Jones.LinearPolariser(c*np.pi/2+np.deg2rad(pbsangle));stage(f'cam{c+1}')
            if camera_jones:layers['camera_optic']=camera_jones[c]
            J=np.asarray(dl.JonesChain(layers).evaluate())
            if fast:
                key=(c,t if atm!=0 and drift!=0 else 0)
                if key not in spatial_cache:
                    field=amp*np.exp(2j*np.pi*(phase_nm+scalar_opd[c])*1e-9/WAVE)
                    psf_local=abs(np.asarray(propagate(jnp.asarray(field[None])))[0])**2
                    spatial_cache[key]=np.array([convolve(v,psf_local) for v in S]);propagation_count+=1
                a,b=J[:,0],J[:,1]
                px,py=np.sum(abs(a)**2),np.sum(abs(b)**2)
                weights=np.array([px+py,px-py,2*np.sum((a*b.conj()).real)])*.5
                frames[component,h,f,c]=np.einsum('k,kij->ij',weights,spatial_cache[key])
                leak[component,h,f,c]=weights[0]*spatial_cache[key][0]
            else:
                J=np.broadcast_to(J,(N,N,2,2))
                R=responses(J,amp,(phase_nm+(0 if camera_ops else ncpa[c]))*1e-9);propagation_count+=4
                frames[component,h,f,c]=sum(convolve(S[k],R[k]) for k in range(3))
                leak[component,h,f,c]=convolve(S[0],R[0])
    def demod(F):
        sd=F[:,:,0,0]-F[:,:,0,1]
        dd=((F[:,:,0,0]-F[:,:,0,1])-(F[:,:,1,0]-F[:,:,1,1]))/2
        return np.array([sd[:,0],dd[:,0],(dd[:,0]-dd[:,1])/2])
    noise_cfg=noise_configuration(p);expected_frames=frames.copy()
    if p.get('_propagation_only'):return dict(frames=frames,leak=leak,source=S,psf=abs(np.asarray(propagate(jnp.asarray(amp[None].astype(complex))))[0])**2)
    if noise_cfg['enabled']:frames=draw_noise(expected_frames,noise_cfg,np.random.default_rng(noise_cfg['seed']))
    dem=demod(frames);leakage=demod(leak)[2]
    recovered=np.array([frames.sum(axis=3).mean(axis=(0,1,2)),dem[2,0],dem[2,1]])
    # Reference is diffraction-limited at the same sampling and finite field.
    ideal=np.asarray(propagate(jnp.asarray(amp[None].astype(complex))))[0]
    psf=abs(ideal)**2
    reference=np.array([convolve(v,psf) for v in S])
    flux=float(S[0].sum())
    def pack(v):return np.asarray(v,dtype=float).round(9).tolist()
    def support(v,valid=mask):return pack(np.where(valid,v,np.nan))
    def matrix_preview(element):
        J=np.asarray(element.evaluate())
        return {'power':pack(abs(J)**2),'phase':pack(np.where(abs(J)>1e-12,np.angle(J),np.nan))}
    def optic_preview(o):
        J=np.broadcast_to(np.asarray(o.jones(mask).evaluate()),(N,N,2,2))
        transmission=(abs(J)**2).sum(axis=(-1,-2))/2
        valid=(r<=1)&(transmission>0)
        common_opd,diff_opd=o.wavefronts(mask)
        return {'transmission':support(transmission,valid),'opd':support(common_opd,valid),'differential':support(diff_opd,valid)}
    preview_arms=camera_ops or [InsertedOptic({'type':'wavefront','mode':p.get(f'mode{c+1}','defocus' if c==0 else 'astigmatism'),'amount':p.get(f'ncpa{c+1}',20 if c==0 else -15)}) for c in range(2)]
    previews={'effects':[optic_preview(o) for o in effect_objects],
      'arms':[optic_preview(o) for o in preview_arms],
      'hwp':[matrix_preview(dl.Jones.HalfWavePlate(np.deg2rad(q*22.5+h*(45+herror)))) for q in range(2) for h in range(2)],
      'flc':[matrix_preview(dl.Jones.Retarder(np.deg2rad(ret),np.deg2rad(a))) for a in (flca,flcb)],
      'pbs':[matrix_preview(dl.Jones.LinearPolariser(c*np.pi/2+np.deg2rad(pbsangle))) for c in range(2)]}
    result={'n':M,'pupil_n':N,'dx':DX,'wavelength_nm':750,'pupil_extent_m':8.8,
      'interferometry':None if p.get('_skip_analysis') else analyse_interferometry(p,MASKS,frames,S,psf,recovered[0],WAVE,DIAM,DX,expected_frames=expected_frames,noise_cfg=noise_cfg),
      'ideal_psf':pack(psf),'source':pack(S),'reference':pack(reference),'recovered':pack(recovered),
      'residual':pack(recovered-reference),'leakage':pack(leakage),'demod':pack(dem),
      'noise':noise_cfg,'frames':pack(frames),'pupil':support(amp),'ncpa':support(np.array(ncpa)),'atmosphere':pack(atmos),'optic_previews':previews,
      'metrics':{'propagation_mode':'scalar + uniform Jones' if fast else 'spatial Jones','camera_field_propagations':propagation_count,'seconds':round(time.time()-begin,2),'captured_reference_flux':float(reference[0].sum()),
      'captured_psf_flux':float(psf.sum()),'input_flux':flux,'max_ideal_Q_error':float(abs(recovered[1]-reference[1]).max()),
      'dlux':importlib.metadata.version('dLux'),'backend':'dLux JonesChain + Wavefront.propagate (MFT)'},
      'settings':p}
    if p.get('_capture_bundle'):result['_bundle']=dict(frames=expected_frames,source=S,psf=psf,leak=leak)
    return result

def json_safe(value):
    """JSON null transports NaN masks; the client restores NaN in arrays."""
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,list):return [json_safe(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

# Staged jobs retain full-precision arrays on the local server, never in browser state.
JOBS={}
def staged(action, request):
    import uuid
    if action=='calibrate':
        from instrument_calibration import build,CACHE,signature
        configure_sampling(request)
        entry=CACHE.get(signature(request))
        if entry is None:entry=build(request,simulate,MASKS,WAVE,DIAM,DX)
        return dict(calibration=entry['summary'],message='Internal calibration measured and fitted')
    if action=='propagate':
        p=dict(request,photon_noise=False,read_noise=0,_capture_bundle=True,_skip_analysis=True)
        preview=simulate(p);bundle=preview.pop('_bundle')
        token=uuid.uuid4().hex
        JOBS.clear()  # Bound memory; older tabs get an explicit expired-job error.
        JOBS[token]=dict(settings=dict(request),bundle=bundle,preview=preview)
        return dict(job=token,preview=preview,message='Noiseless propagation ready · generate images next')
    token=request.get('job');job=JOBS.get(token)
    if job is None:raise ValueError('Propagation cache expired. Run propagation again.')
    p=dict(job['settings'],_fit=bool(request.get('_fit',False)));configure_sampling(p);b=job['bundle']
    if action=='generate':
        for key in ('simulation_enabled','photon_noise','read_noise','exposure_electrons','n_images','evolve_atmosphere','noise_seed'):
            if key in request.get('simulation',{}):p[key]=request['simulation'][key]
        job['settings']=dict(p)
        enabled=bool(p.get('simulation_enabled',False));n=int(p.get('n_images',8)) if enabled else 1
        if not 1<=n<=128:raise ValueError('n-images must be between 1 and 128.')
        if n*b['frames'].nbytes>512*1024**2:raise ValueError('This image stack exceeds 512 MB. Reduce n-images or detector pixels.')
        cfg=noise_configuration(dict(p,noise_samples=32))
        if not enabled:cfg.update(enabled=False,photon=False,read=0)
        rng=np.random.default_rng(cfg['seed']);stack=[];expected=[]
        for i in range(n):
            frames=b['frames']
            if enabled and p.get('evolve_atmosphere') and i:
                evolved=simulate(dict(p,_propagation_only=True,photon_noise=False,read_noise=0,seed=(int(p.get('seed',1))+i*137)%10000))
                frames=evolved['frames']
            stack.append(draw_noise(frames,cfg,rng) if cfg['enabled'] else frames.copy())
            expected.append(frames)
        job['stack']=np.asarray(stack);job['expected_stack']=expected;job['expected_mean']=np.mean(expected,axis=0)
        job['noise']=cfg
        return dict(job=token,n_images=n,frames=job['stack'].mean(axis=0).tolist(),message=f'{n} image sequences generated (16 reads per sequence) · extract next')
    if 'stack' not in job:raise ValueError('Generate images before extracting visibilities.')
    stack=job['stack'];frames=stack.mean(axis=0)
    # Reuse visualization construction, but never reapply detector noise.
    import copy
    result=copy.deepcopy(job['preview'])
    dd=((frames[:,:,0,0]-frames[:,:,0,1])-(frames[:,:,1,0]-frames[:,:,1,1]))/2
    dem=np.array([(frames[:,:,0,0]-frames[:,:,0,1])[:,0],dd[:,0],(dd[:,0]-dd[:,1])/2])
    recovered=np.array([frames.sum(axis=3).mean(axis=(0,1,2)),dem[2,0],dem[2,1]])
    result.update(frames=frames.tolist(),demod=dem.tolist(),recovered=recovered.tolist(),residual=(recovered-np.asarray(result['reference'])).tolist(),settings=p,noise=job['noise'])
    calibration=None
    if p.get('calibration_enabled'):
        from instrument_calibration import CACHE,signature,build
        calibration=CACHE.get(signature(p))
        if calibration is None:calibration=build(p,simulate,MASKS,WAVE,DIAM,DX)
    if calibration is not None:
        from instrument_calibration import correct_images
        result['image_calibration']=correct_images(calibration,frames,result['reference'],b['leak'])
    result['interferometry']=analyse_interferometry(p,MASKS,frames,b['source'],b['psf'],recovered[0],WAVE,DIAM,DX,expected_frames=job['expected_mean'],image_stack=stack,expected_stack=job['expected_stack'],calibration=calibration)
    result['image_stack']=dict(n_images=len(stack),evolving_atmosphere=bool(p.get('simulation_enabled') and p.get('evolve_atmosphere')))
    return result

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT),**kw)
    def do_POST(self):
        if self.path not in ('/api/simulate','/api/compile','/api/propagate','/api/generate','/api/extract','/api/calibrate'):self.send_error(404);return
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<20000:raise ValueError('Invalid request size')
            settings=json.loads(self.rfile.read(length))
            if not isinstance(settings,dict):raise ValueError('Expected settings object')
            with LOCK:payload=staged(self.path.split('/')[-1],settings) if self.path in ('/api/propagate','/api/generate','/api/extract','/api/calibrate') else compile_configuration(settings) if self.path=='/api/compile' else simulate(settings)
            body=json.dumps(json_safe(payload),allow_nan=False,separators=(',',':')).encode()
            self.send_response(200)
        except Exception as e:
            body=json.dumps({'error':str(e)}).encode();self.send_response(400)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766);args=parser.parse_args()
    print(f'dLux optical server: http://127.0.0.1:{args.port}/',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
