"""Exact-frequency DFT versus the unchanged splodge and AMICAL extractions.

Loads exactly the 108 saved point/binary images; recomputes all three methods.
Additional image-size runs are explicitly separate numerical controls.
"""
from pathlib import Path
import argparse, gc, hashlib, itertools, json, time
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from nrm_splodge import DirectFourierExtractor, NRMModel, SplodgeExtractor
from analytic_injections import source_image, visibility
from amical_recovery_adapter import extract as amical_extract

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/injection_recoveries'
OUT=ROOT/'outputs/direct_sampling';OUT.mkdir(exist_ok=True)
IDS=['vampires_7h','vampires_9h','vampires_18hNudged','niriss']
MAS=np.pi/(180*3600*1000)
STYLES={'direct':('Exact-frequency DFT','#148651','o'),
        'splodge':('Current splodge projection','#167b98','s'),
        'amical':('AMICAL fft core','#cd601c','x')}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def closure(v,tri):return np.angle(v[...,tri[:,0]]*v[...,tri[:,1]]*v[...,tri[:,2]].conj())
def wrap(x):return np.angle(np.exp(1j*x))
def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def errors(v,truth,tri):
    good=np.abs(truth)>1e-3;ct=np.all(good[tri],axis=1)
    return dict(max_complex_error=float(np.max(abs(v-truth))),
        rms_complex_error=float(np.sqrt(np.mean(abs(v-truth)**2))),
        max_v2_error=float(np.max(abs(abs(v)**2-abs(truth)**2))),
        max_phase_error_deg=float(np.max(abs(np.angle(v[good]*truth[good].conj())))*180/np.pi) if good.any() else None,
        max_closure_error_deg=float(np.max(abs(wrap(closure(v,tri)[ct]-closure(truth,tri)[ct])))*180/np.pi) if ct.any() else None,
        excluded_phase_baselines=int((~good).sum()),excluded_closure_triangles=int((~ct).sum()))

def fit_binary(v,b,wl,res):
    def residual(p):
        z=visibility(b,wl,[[0,0],[p[0]*res,p[1]*res]],[1,np.exp(p[2])])-v
        return np.r_[z.real,z.imag]
    trials=[least_squares(residual,[s*np.cos(a),s*np.sin(a),np.log(f)],
        bounds=([-4,-4,np.log(.005)],[4,4,0]),max_nfev=300)
        for s,a,f in [(.3,0,.2),(1.,.8,.05),(2.,2.,.4),(.7,-1.,.1)]]
    best=min(trials,key=lambda r:np.linalg.norm(r.fun))
    return dict(dx_mas=float(best.x[0]*res/MAS),dy_mas=float(best.x[1]*res/MAS),
        flux_ratio=float(np.exp(best.x[2])),rms_complex_residual=float(np.sqrt(np.mean(best.fun**2)*2)))

def run(mask):
    start=time.time();out=OUT/mask;out.mkdir(exist_ok=True)
    oldfile=OLD/mask/'recovery.npz';oldmetrics=OLD/mask/'metrics.json'
    m=json.loads(oldmetrics.read_text());d=np.load(oldfile)
    cube=d['cube'];truth=d['truth'];b=d['baselines'];tri=d['triangles'];pairs=d['pairs']
    xy=np.array(m['geometry']['centers_m']);wl=m['wavelength_m'];size=m['shape_size_m']
    shape=m['geometry']['hole_shape'];pix=m['pixel_scale_mas']*MAS;n=m['image_n']
    cases=m['cases'];flux=np.array([sum(c['fluxes']) for c in cases]);freq=b/wl
    print(mask+': exact DFT on 27 saved images; rechecking existing methods',flush=True)
    ex=DirectFourierExtractor(freq,pix)
    raw=np.asarray(ex.extract(cube)['coefficients']);direct=raw/raw[0]/flux[:,None]
    # Independent NumPy full 2-D sum on two images and three frequencies.
    axis=(np.arange(n)-(n-1)/2)*pix;x,y=np.meshgrid(axis,axis)
    checks=[]
    for k in [1,7]:
        for j in [0,len(b)//2,len(b)-1]:
            u,v=freq[j]
            reference=np.sum(cube[k]*np.exp(-2j*np.pi*(u*x+v*y)))/n
            checks.append(abs(reference-raw[k,j]))
    assert max(checks)<2e-14
    with jax.enable_x64(False):
        raw32=np.asarray(DirectFourierExtractor(freq,pix).extract(jnp.asarray(cube,dtype=jnp.float32))['coefficients'])
    v32=raw32/raw32[0]/flux[:,None]
    model=NRMModel(xy,hole_diameter=size,hole_shape=shape,wavelength=wl,pupil_n=512,
        pupil_extent=7.2 if mask=='niriss' else 8.4,image_n=n,pixel_scale=pix)
    fields=model.fields();spl=SplodgeExtractor(fields,model.pairs)
    sc=np.asarray(spl.extract(cube)['coefficients']);splodge=sc/sc[0]/flux[:,None]
    np.testing.assert_allclose(splodge,d['recovered'],atol=2e-12,rtol=0)
    am=amical_extract(cube,xy,wl,pix,size)
    ac=am['aligned'];amical=ac/ac[0]/flux[:,None]
    np.testing.assert_allclose(amical,d['amical'],atol=2e-12,rtol=0)
    results={'direct':direct,'splodge':splodge,'amical':amical}
    records=[]
    for k,c in enumerate(cases):
        inputs={key:c[key] for key in ['name','kind','positions','fluxes','ratio','separation_lambda_over_bmax','angle_deg'] if key in c}
        records.append(dict(**inputs,**{key:errors(v[k],truth[k],tri) for key,v in results.items()}))
    # Frequency offset in FFT-pixel units: direct evaluation never rounds these.
    offsets=freq*n*pix-np.round(freq*n*pix)
    # Keep finite-field and detector sampling checks separate from the original images.
    sel=d['convergence_indices'];chosen=[cases[k] for k in sel]
    print(mask+': field-of-view and detector-pitch controls',flush=True)
    controls={};control_arrays={}
    for label,nn,pp in [('field_2x',2*n,pix),('field_4x',4*n,pix),('pitch_half',2*n,pix/2)]:
        cc=np.array([source_image(xy,wl,size,shape,nn,pp,c['positions'],c['fluxes']) for c in chosen])
        ff=np.asarray(DirectFourierExtractor(freq,pp).extract(cc)['coefficients'])
        vv=ff/ff[0]/flux[sel,None]
        control_arrays[label]=vv
        controls[label]=dict(image_n=nn,pixel_scale_mas=pp/MAS,
            max_change_vs_base=float(np.max(abs(vv-direct[sel]))),
            max_error_vs_truth=float(np.max(abs(vv-truth[sel]))),
            case_errors=[errors(v,truth[k],tri) for v,k in zip(vv,sel)])
        del cc,ff
    fit_index=7;res=wl/np.linalg.norm(b,axis=1).max()
    fits={key:fit_binary(v[fit_index],b,wl,res) for key,v in results.items()}
    fits['analytic_truth']=fit_binary(truth[fit_index],b,wl,res)
    fits['injected_offset_mas']=(np.array(cases[fit_index]['positions'][1])/MAS).tolist()
    fits['injected_flux_ratio']=.1;fits['case']=cases[fit_index]['name']
    denominators=abs(raw[0])/abs(np.sum(cube[0])/n)
    metadata=dict(mask=mask,source_geometry=m['geometry'],wavelength_m=wl,image_n=n,pixel_scale_mas=pix/MAS,
        source_arrays_sha256=hashlib.sha256(oldfile.read_bytes()).hexdigest(),
        source_metrics_sha256=hashlib.sha256(oldmetrics.read_bytes()).hexdigest(),
        reused_input='Exactly the saved physical images; splodge and AMICAL recomputed and checked against previous outputs.',
        normalisation='DFT(image)/DFT(centred point reference) / known incident flux. No image-by-image DC normalisation.',
        cases=records,binary_fit=fits,controls=controls,control_indices=sel.tolist(),
        validation=dict(numpy_sum_max_difference=float(max(checks)),
            float32_vs_float64_max_change=float(np.max(abs(v32-direct))),
            splodge_rerun_max_difference=float(np.max(abs(splodge-d['recovered']))),
            amical_rerun_max_difference=float(np.max(abs(amical-d['amical']))),
            flux_scaling_error=float(np.max(abs(raw[2]/raw[0]-2.5))),
            min_reference_amplitude_relative_to_dc=float(denominators.min()),
            max_reference_amplitude_relative_to_dc=float(denominators.max()),
            max_fractional_fft_pixel_offset=float(np.max(abs(offsets)))),
        amical=m['amical'],elapsed_seconds=time.time()-start)
    (out/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
    np.savez_compressed(out/'comparison.npz',direct=direct,splodge=splodge,amical=amical,truth=truth,
        raw_dft=raw,reference_relative_to_dc=denominators,frequencies=freq,fft_pixel_offsets=offsets,
        baselines=b,pairs=pairs,triangles=tri,control_indices=sel,**control_arrays)
    # Point and binary observables, with residuals for all three methods.
    for k,stem,title in [(1,'01_offset_point','Offset point: (0.35, 0.21) λ/Bmax'),
                          (7,'02_binary','Binary: f=0.1, 0.75 λ/Bmax, 37°')]:
        fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
        target=[abs(truth[k])**2,np.angle(truth[k])*180/np.pi,closure(truth[k],tri)*180/np.pi]
        for col,tgt in enumerate(target):axs[0,col].plot(tgt,'k-',lw=1,label='Analytic')
        for key,vv in results.items():
            label,color,marker=STYLES[key];v=vv[k]
            values=[abs(v)**2,np.angle(v)*180/np.pi,closure(v,tri)*180/np.pi]
            residual=[values[0]-target[0],np.angle(v*truth[k].conj())*180/np.pi,
                      wrap(closure(v,tri)-closure(truth[k],tri))*180/np.pi]
            for col in range(3):
                axs[0,col].plot(values[col],marker,color=color,ms=3,label=label,alpha=.8)
                axs[1,col].plot(residual[col],marker,color=color,ms=3,label=label,alpha=.8)
        for col,name in enumerate(['Squared visibility','Visibility phase [deg]','Closure phase [deg]']):
            axs[0,col].set_title(name);axs[1,col].set_title('Recovered − analytic')
            for row in range(2):axs[row,col].set_xlabel('Triangle index' if col==2 else 'Baseline index');axs[row,col].grid(alpha=.2)
        axs[0,0].legend(fontsize=7);fig.suptitle(m['geometry']['title']+' · '+title,fontsize=14)
        save(fig,out,stem)
    # Error versus separation; each column separates the two contrast groups.
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for row,ratio in enumerate([.1,1.]):
        chosen_ix=[i for i,c in enumerate(cases) if c.get('ratio')==ratio]
        for key,(label,color,marker) in STYLES.items():
            for col,errkey in enumerate(['max_complex_error','max_v2_error','max_closure_error_deg']):
                axs[row,col].scatter([cases[i]['separation_lambda_over_bmax'] for i in chosen_ix],
                    [max(records[i][key][errkey],1e-16) for i in chosen_ix],marker=marker,color=color,s=25,label=label,alpha=.75)
        for col,name in enumerate(['max |ΔV|','max |ΔV²|','max |ΔCP| [deg]']):
            axs[row,col].set(yscale='log',xlabel='Separation [λ/Bmax]',ylabel=name,title=f'Companion/primary flux = {ratio}');axs[row,col].grid(alpha=.2)
    axs[0,0].legend(fontsize=7);fig.suptitle(m['geometry']['title']+' · all 24 binaries; three orientations at each separation',fontsize=14)
    save(fig,out,'03_sweep')
    # Off-grid sample locations and finite-window residuals.
    fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    axs[0].scatter(offsets[:,0],offsets[:,1],s=15)
    axs[0].axhline(0,color='.7',lw=.6);axs[0].axvline(0,color='.7',lw=.6)
    axs[0].set(xlim=(-.52,.52),ylim=(-.52,.52),aspect='equal',xlabel='u offset [FFT pixels]',ylabel='v offset [FFT pixels]',title='Exact frequencies relative to FFT grid')
    for vv,label in [(direct[sel],'Original field'),(control_arrays['field_2x'],'2× field width'),(control_arrays['field_4x'],'4× field width'),(control_arrays['pitch_half'],'Half pitch, original field')]:
        axs[1].semilogy(np.maximum(np.max(abs(vv-truth[sel]),axis=1),1e-16),'o-',label=label)
    axs[1].set_xticks(range(len(sel)),[str(k) for k in sel]);axs[1].set(xlabel='Injection index',ylabel='max |V − analytic|',title='Direct sampling: numerical controls');axs[1].legend(fontsize=7)
    for key,(label,color,marker) in STYLES.items():
        axs[2].semilogy(np.maximum(np.max(abs(results[key]-truth),axis=1),1e-16),marker+'-',color=color,ms=3,label=label)
    axs[2].set(xlabel='Injection index',ylabel='max |V − analytic|',title='All 27 injections');axs[2].legend(fontsize=7)
    fig.suptitle(m['geometry']['title']+' · exact sampled-image DFT is not an infinite-field transform',fontsize=14)
    save(fig,out,'04_sampling')
    print(mask+': '+json.dumps({key:records[7][key]['max_complex_error'] for key in results}),flush=True)
    gc.collect();jax.clear_caches()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mask',choices=IDS);args=parser.parse_args()
    for name in ([args.mask] if args.mask else IDS):run(name)
