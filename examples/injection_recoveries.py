"""Deterministic, source-backed NRM point/binary injection recoveries.

Run with PYTHONPATH=src python examples/injection_recoveries.py [--mask ID].
Independent continuous-aperture injection; dLux/JAX extraction; analytic truth.
"""
from pathlib import Path
import argparse, gc, json, itertools, time
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.optimize import least_squares
from nrm_splodge import NRMModel,SplodgeExtractor,image_fft
from analytic_injections import source_image,visibility,exact_fields,aperture_amplitude
from amical_recovery_adapter import extract as amical_extract

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/injection_recoveries'
OUT.mkdir(exist_ok=True)
MAS=np.pi/(180*3600*1000)
IDS=['vampires_7h','vampires_9h','vampires_18hNudged','niriss']
GEOMS={g['id']:g for g in json.loads((ROOT/'outputs/geometry_review/geometries.json').read_text())['geometries']}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def closure(v,tri):
    return np.angle(v[...,tri[:,0]]*v[...,tri[:,1]]*v[...,tri[:,2]].conj())

def phase_difference(a,b):return np.angle(np.exp(1j*(a-b)))

def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

def run(mask):
    t=time.time();g=GEOMS[mask];out=OUT/mask;out.mkdir(exist_ok=True)
    centres=np.array(g['centers_m']);shape=g['hole_shape']
    size=g.get('hole_diameter_m',g.get('hole_flat_to_flat_m'))
    wl=4.3e-6 if mask=='niriss' else 750e-9
    pix=(65 if mask=='niriss' else 6)*MAS
    n=128 if mask=='niriss' else 256
    extent=7.2 if mask=='niriss' else 8.4
    pairs=np.array(list(itertools.combinations(range(len(centres)),2)))
    b=centres[pairs[:,1]]-centres[pairs[:,0]];bmax=np.linalg.norm(b,axis=1).max();res=wl/bmax
    lookup={tuple(p):i for i,p in enumerate(pairs)}
    tri=np.array([[lookup[i,j],lookup[j,k],lookup[i,k]] for i,j,k in itertools.combinations(range(len(centres)),3)])
    cases=[dict(name='centred_point',positions=[[0.,0.]],fluxes=[1.],kind='point'),
           dict(name='offset_point',positions=[[.35*res,.21*res]],fluxes=[1.],kind='point'),
           dict(name='scaled_point',positions=[[0.,0.]],fluxes=[2.5],kind='point')]
    for ratio in [.1,1.]:
        for sep in [.25,.75,1.5,3.]:
            for angle in [0.,37.,83.]:
                r=sep*res;phi=np.deg2rad(angle)
                cases.append(dict(name=f'binary_f{ratio}_s{sep}_a{angle}',kind='binary',ratio=ratio,
                    separation_lambda_over_bmax=sep,angle_deg=angle,
                    positions=[[0.,0.],[r*np.cos(phi),r*np.sin(phi)]],fluxes=[1/(1+ratio),ratio/(1+ratio)]))
    print(f'{mask}: {len(cases)} injections; generating independent continuous-aperture images',flush=True)
    cube=np.array([source_image(centres,wl,size,shape,n,pix,c['positions'],c['fluxes']) for c in cases])
    reference_flux=cube[0].sum();cube/=reference_flux
    truth=np.array([visibility(b,wl,c['positions'],c['fluxes']) for c in cases])
    incident=np.array([sum(c['fluxes']) for c in cases])
    # Isolated-splodge analytic expectation for this full-kernel projection:
    # G(s)=sum |A(theta)|^2 |A(theta-s)|^2 / sum |A(theta)|^4.
    # Unlike V(b), this includes the source offset within the single-hole beam.
    axis=(np.arange(n)-(n-1)/2)*pix;xx,yy=np.meshgrid(axis,axis)
    envelope=aperture_amplitude(xx,yy,wl,size,shape)**2
    gains=[];weighted_truth=[]
    for case in cases:
        gain=np.array([np.sum(envelope*aperture_amplitude(xx-sx,yy-sy,wl,size,shape)**2)/np.sum(envelope**2)
                       for sx,sy in case['positions']])
        flux=np.array(case['fluxes']);gains.append(gain.tolist())
        phasors=np.exp(-2j*np.pi*np.array(case['positions'])@b.T/wl)
        weighted_truth.append((flux*gain)@phasors/flux.sum())
    weighted_truth=np.array(weighted_truth)
    captured=cube.sum(axis=(1,2))/incident
    exact=exact_fields(centres,wl,size,shape,n,pix)/np.sqrt(reference_flux)
    terms=exact[pairs[:,0]]*exact[pairs[:,1]].conj()
    dc=np.sum(abs(exact)**2,axis=0)
    control=dc[None]+2*np.real(np.einsum('sb,byx->syx',truth,terms))
    def project(images):
        return np.einsum('byx,syx->sb',terms.conj(),images)/np.sum(abs(terms)**2,axis=(1,2))
    exact_raw=project(cube)
    exact_v=exact_raw/exact_raw[0]/incident[:,None]
    control_raw=project(control)
    control_v=control_raw/control_raw[0]
    # Joint coefficient diagnostic with DC, all cosines and sines; not the primary extractor.
    basis=np.concatenate([dc[None],2*terms.real,-2*terms.imag]).reshape(1+2*len(b),-1)
    norms=np.linalg.norm(basis,axis=1);basis/=norms[:,None]
    gram=basis@basis.T
    rhs=basis@control.reshape(len(cases),-1).T
    sol=np.linalg.solve(gram,rhs)/norms[:,None]
    joint=(sol[1:1+len(b)]+1j*sol[1+len(b):]).T
    joint_error=float(np.max(abs(joint-truth)))
    del basis,gram,rhs,sol,control
    def dl_extract(pupil_n,images,precision_check=False):
        model=NRMModel(centres,hole_diameter=size,hole_shape=shape,wavelength=wl,
            pupil_n=pupil_n,pupil_extent=extent,image_n=n,pixel_scale=pix)
        fields=model.fields()
        ex=SplodgeExtractor(fields,model.pairs)
        c=np.asarray(ex.extract(jnp.asarray(images))['coefficients'])
        pupil=np.asarray(model.pupils()).sum(axis=0)
        # A scalar mismatch is removed by calibrator division; inspect PSF shape as well.
        psf=np.array(model.image(jnp.zeros(len(centres)),fields));psf/=psf.sum()
        kernel=np.asarray(ex.kernels[0])
        c32=None
        if precision_check:
            with jax.enable_x64(False):
                ex32=SplodgeExtractor(fields.astype(jnp.complex64),model.pairs.astype(jnp.int32))
                c32=np.asarray(ex32.extract(jnp.asarray(images,dtype=jnp.float32))['coefficients'])
        return c,pupil,psf,kernel,c32
    print(f'{mask}: dLux 512-pixel pupil extraction',flush=True)
    raw,pupil,psf,kernel,raw32=dl_extract(512,cube,precision_check=True)
    recovered=raw/raw[0]/incident[:,None]
    # Selected centred/offset/unequal/wide cases for pupil-resolution convergence.
    select=[0,1,7,14,26]
    print(f'{mask}: 1024-pixel pupil convergence and AMICAL core',flush=True)
    high,_,_,_,_=dl_extract(1024,cube[select])
    high_v=high/high[0]/incident[select,None]
    am=amical_extract(cube,centres,wl,pix,size)
    assert np.array_equal(am['pairs'],pairs)
    amv=am['aligned']/am['aligned'][0]/incident[:,None]
    amnative=am['native']/am['native'][0]/incident[:,None]
    # AMICAL bispectra must agree with the adapter's oriented complex outputs.
    amcp=np.angle(am['bispectra']/am['bispectra'][0])
    np.testing.assert_allclose(phase_difference(amcp,closure(amv,am['triangles'])),0,atol=2e-12)
    def errors(v,index):
        z=truth[index];amp=np.abs(z);valid=amp>1e-3
        cp=closure(v,tri);cpt=closure(z,tri)
        good=np.all(amp[tri]>1e-3,axis=1)
        return dict(max_complex_error=float(np.max(abs(v-z))),
            rms_complex_error=float(np.sqrt(np.mean(abs(v-z)**2))),
            max_v2_error=float(np.max(abs(abs(v)**2-abs(z)**2))),
            max_phase_error_deg=float(np.max(abs(np.angle(v[valid]*z[valid].conj())))*180/np.pi) if valid.any() else None,
            max_closure_error_deg=float(np.max(abs(phase_difference(cp[good],cpt[good])))*180/np.pi) if good.any() else None,
            excluded_low_visibility_baselines=int((~valid).sum()),excluded_triangles=int((~good).sum()))
    records=[]
    for k,c in enumerate(cases):
        records.append(dict(**c,ours=errors(recovered[k],k),continuous_template=errors(exact_v[k],k),
            fixed_envelope_control=errors(control_v[k],k),amical=errors(amv[k],k),
            isolated_splodge_gains=gains[k],
            isolated_splodge_max_error_vs_baseline_truth=float(np.max(abs(weighted_truth[k]-truth[k]))),
            continuous_projection_minus_isolated_expectation=float(np.max(abs(exact_v[k]-weighted_truth[k]))),
            captured_flux_relative_to_calibrator=float(captured[k])))
    # Fit one unequal binary with the analytic baseline-centre model using independent starts.
    fit_index=7 # f=.1, separation=.75 lambda/Bmax, angle37deg
    def fit(v):
        def residual(p):
            f=np.exp(p[2]);pred=visibility(b,wl,[[0,0],[p[0]*res,p[1]*res]],[1,f])
            z=pred-v;return np.r_[z.real,z.imag]
        trials=[least_squares(residual,[s*np.cos(a),s*np.sin(a),np.log(f)],
            bounds=([-4,-4,np.log(.005)],[4,4,np.log(1.)]),max_nfev=300)
            for s,a,f in [(.3,0,.2),(1.,.8,.05),(2.,2.,.4),(.7,-1.,.1)]]
        best=min(trials,key=lambda q:np.linalg.norm(q.fun))
        return dict(dx_mas=float(best.x[0]*res/MAS),dy_mas=float(best.x[1]*res/MAS),
            flux_ratio=float(np.exp(best.x[2])),rms_complex_residual=float(np.sqrt(np.mean(best.fun**2)*2)))
    fits=dict(case=cases[fit_index]['name'],injected_offset_mas=(np.array(cases[fit_index]['positions'][1])/MAS).tolist(),
        injected_flux_ratio=.1,analytic_truth=fit(truth[fit_index]),ours=fit(recovered[fit_index]),amical=fit(amv[fit_index]))
    metrics=dict(mask=mask,geometry=g,wavelength_m=wl,pixel_scale_mas=pix/MAS,image_n=n,pupil_n=512,
        resolution_mas=res/MAS,shape_size_m=size,baseline_count=len(b),closure_count=len(tri),
        dtype=str(raw.dtype),cases=records,binary_fit=fits,
        validation=dict(joint_fixed_envelope_max_error=joint_error,
          float32_vs_float64_max_change=float(np.max(abs(raw32/raw32[0]/incident[:,None]-recovered))),
          linear_flux_scaling_error=float(np.max(abs(raw[2]/raw[0]-2.5))),
          selected_convergence_cases=[cases[k]['name'] for k in select],
          pupil_512_to_1024_max_change=float(np.max(abs(high_v-recovered[select]))),
          pupil_512_vs_continuous_template_max_change=float(np.max(abs(recovered-exact_v))),
          pupil_1024_vs_continuous_template_max_change=float(np.max(abs(high_v-exact_v[select]))),
          amical_native_vs_aligned_max_change=float(np.max(abs(amnative-amv))),
          normalized_dlux_psf_rms=float(np.sqrt(np.mean((psf-cube[0])**2))),
          max_amical_overlap_matrix_departure=am['overlap_max']),
        amical=dict(commit=am['commit'],scope=am['scope'],peakmethod='fft',cutoff=1e-4,n_wl=1,
                    lookup='Reviewed centres, selected wavelength and pixel scale supplied explicitly; stock mask catalogue not used.'),
        elapsed_seconds=time.time()-t)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    np.savez_compressed(out/'recovery.npz',cube=cube,truth=truth,isolated_splodge_truth=weighted_truth,recovered=recovered,continuous_template=exact_v,
        control=control_v,joint=joint,amical=amv,amical_native=amnative,baselines=b,pairs=pairs,triangles=tri,
        high_resolution=high_v,convergence_indices=select,kernel=kernel,pupil=pupil)
    # 1. Trace a binary from pupil through interferogram and Fourier plane.
    k=fit_index
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    axs[0,0].imshow(pupil,origin='lower',extent=np.array([-1,1,-1,1])*extent/2,cmap='gray_r')
    axs[0,0].set(title=f"{g['title']}: dLux pupil",xlabel='x [m]',ylabel='y [m]')
    for ax,im,title in [(axs[0,1],cube[0],'Independent centred-point PSF'),(axs[0,2],cube[k],'Physical binary: sum of displaced PSFs')]:
        ax.imshow(im,origin='lower',norm=LogNorm(vmin=cube[0].max()*1e-6,vmax=cube[0].max()),cmap='magma')
        ax.set(title=title,xlabel='Detector x [pixel]',ylabel='Detector y [pixel]')
    spectrum=abs(np.asarray(image_fft(jnp.asarray(cube[k]))))
    fourier_extent=np.array([-n/2-.5,n/2-.5,-n/2-.5,n/2-.5])*wl/(n*pix)
    axs[1,0].imshow(spectrum,origin='lower',extent=fourier_extent,norm=LogNorm(vmin=spectrum.max()*1e-5,vmax=spectrum.max()),cmap='magma')
    axs[1,0].scatter(*b.T,s=10,facecolors='none',edgecolors='cyan',lw=.5)
    axs[1,0].set(title='Fourier amplitude + baseline centres',xlabel='u × λ [m]',ylabel='v × λ [m]')
    axs[1,1].imshow(abs(kernel),origin='lower',extent=fourier_extent,cmap='viridis')
    peak=b[0];width=2*size+.2
    axs[1,1].set(xlim=(peak[0]-width,peak[0]+width),ylim=(peak[1]-width,peak[1]+width),title='Matched splodge: first baseline',xlabel='u × λ [m]',ylabel='v × λ [m]')
    axs[1,2].plot(truth[k].real,truth[k].imag,'o',ms=4,label='Analytic V at baseline centre')
    axs[1,2].plot(recovered[k].real,recovered[k].imag,'x',ms=5,label='JAX/dLux projection')
    axs[1,2].set(aspect='equal',title='Recovered complex visibility',xlabel='Re V',ylabel='Im V');axs[1,2].legend(fontsize=8)
    fig.suptitle(f"{g['title']} · λ={wl*1e6:g} μm · binary f=0.1, separation=0.75 λ/Bmax, angle=37°",fontsize=14)
    save(fig,out,'01_process')
    # 2. Analytic observables and signed residuals.
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    xx=np.arange(len(b));tt=np.arange(len(tri))
    for v,label_,style in [(truth[k],'Analytic','k-'),(recovered[k],'JAX/dLux','o'),(amv[k],'AMICAL core','x')]:
        axs[0,0].plot(xx,abs(v)**2,style,ms=3,label=label_)
        axs[0,1].plot(xx,np.angle(v)*180/np.pi,style,ms=3)
        axs[0,2].plot(tt,closure(v,tri)*180/np.pi,style,ms=2)
    for v,label_,style in [(recovered[k],'JAX/dLux','o'),(amv[k],'AMICAL core','x')]:
        axs[1,0].plot(xx,abs(v)**2-abs(truth[k])**2,style,ms=3,label=label_)
        axs[1,1].plot(xx,np.angle(v*truth[k].conj())*180/np.pi,style,ms=3)
        axs[1,2].plot(tt,phase_difference(closure(v,tri),closure(truth[k],tri))*180/np.pi,style,ms=2)
    for row in range(2):
        for col,title in enumerate(['Squared visibility','Visibility phase [deg]','Closure phase [deg]']):
            axs[row,col].set(title=title if row==0 else 'Recovered − analytic',xlabel='Triangle index' if col==2 else 'Baseline index')
            axs[row,col].grid(alpha=.2)
    axs[0,0].legend(fontsize=8);fig.suptitle(g['title']+' · unequal binary analytic comparison',fontsize=14)
    save(fig,out,'02_analytic_comparison')
    # 3. Sweep includes changing separation, orientation, contrast and point offset.
    fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for ratio,color in [(.1,'#167b98'),(1.,'#cd601c')]:
        ind=[j for j,c in enumerate(cases) if c.get('ratio')==ratio]
        sep=[cases[j]['separation_lambda_over_bmax'] for j in ind]
        for ax,key in zip(axs,['max_complex_error','max_v2_error','max_closure_error_deg']):
            ax.scatter(sep,[records[j]['ours'][key] for j in ind],color=color,label=f'JAX/dLux f={ratio}',s=25)
            ax.scatter(sep,[records[j]['amical'][key] for j in ind],edgecolors=color,facecolors='none',marker='s',s=35,label=f'AMICAL f={ratio}')
            ax.set(yscale='log',xlabel='Separation [λ/Bmax]',title=key.replace('_',' '));ax.grid(alpha=.2)
    axs[0].legend(fontsize=8);fig.suptitle(g['title']+' · 24 binaries; three angles per separation/contrast',fontsize=14)
    save(fig,out,'03_binary_sweep')
    # 4. Error attribution is computed without changing the primary estimator.
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for v,label_ in [(recovered,'dLux pupil + physical source'),(exact_v,'Continuous pupil + physical source'),
                      (weighted_truth,'Isolated-splodge analytic expectation'),
                      (control_v,'Continuous pupil + frozen envelope'),(joint,'Joint solve of frozen-envelope control')]:
        axs[0].semilogy(np.maximum(np.max(abs(v-truth),axis=1),1e-16),'o-',ms=3,label=label_)
    axs[0].set(xlabel='Injection index (0–2 points; 3–26 binaries)',ylabel='max |V recovered − analytic|',title='Sampling, envelope and cross-talk');axs[0].legend(fontsize=7)
    for val,label_ in [(recovered[select],'512 pupil pixels'),(high_v,'1024 pupil pixels')]:
        axs[1].semilogy(np.maximum(np.max(abs(val-exact_v[select]),axis=1),1e-16),'o-',label=label_)
    axs[1].set_xticks(range(len(select)),[str(i) for i in select]);axs[1].set(xlabel='Selected injection index',ylabel='max |V − continuous-template projection|',title='Independent pupil-resolution check');axs[1].legend(fontsize=8)
    fig.suptitle(g['title']+' · diagnostic controls, not alternative truth definitions',fontsize=14)
    save(fig,out,'04_diagnostics')
    print(f'{mask}: done in {time.time()-t:.1f}s; offset point max error {records[1]["ours"]["max_complex_error"]:.3g}; joint control {joint_error:.3g}',flush=True)
    del terms,exact,cube
    gc.collect();jax.clear_caches()
    return metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mask',choices=IDS);args=parser.parse_args()
    for name in ([args.mask] if args.mask else IDS):run(name)
