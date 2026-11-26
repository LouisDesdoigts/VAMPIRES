"""Aperture and analytic-source gallery for choosing injection/recovery tests.

This builds candidate definitions and analytic truth plots, not recovery results.
Run: python examples/plan_injection_tests.py
"""
from pathlib import Path
import ast
import json
import math
import numpy as np
from scipy.special import j1, jn_zeros
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.colors import LogNorm

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'injection_design'
OUT.mkdir(exist_ok=True)
MAS=np.pi/(180*3600*1000)
WL=750e-9
SHA='3cc75f51060192929d002defad53e0157445c7fd'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans',
                     'figure.facecolor':'#fafaf7','axes.facecolor':'#fafaf7',
                     'savefig.facecolor':'#fafaf7','axes.spines.top':False,'axes.spines.right':False})


def mask_coordinates():
    path=ROOT/'reference'/'amical_1_8_1'/'get_infos_obs.py'
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_mask')
    ns={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns['get_mask']


def geometry(centres):
    i,j=np.triu_indices(len(centres),1)
    b=centres[j]-centres[i]
    all_b=np.concatenate([np.zeros((1,2)),b,-b])
    separation=np.linalg.norm(all_b[:,None]-all_b[None,:],axis=-1)
    np.fill_diagonal(separation,np.inf)
    closest=np.unravel_index(separation.argmin(),separation.shape)
    return b,all_b,float(separation.min()),closest


def source_visibility(kind,u,v):
    """Normalised analytic sky visibilities, negative Fourier exponential."""
    if kind=='point':
        return np.exp(-2j*np.pi*(u*12*MAS+v*(-6)*MAS))
    if kind=='binary':
        return (1+.2*np.exp(-2j*np.pi*(u*20*MAS+v*10*MAS)))/1.2
    if kind=='gaussian':
        pa=np.deg2rad(30);major=u*np.cos(pa)+v*np.sin(pa);minor=-u*np.sin(pa)+v*np.cos(pa)
        sigma=np.array([16,8])*MAS/(2*np.sqrt(2*np.log(2)))
        return np.exp(-2*np.pi**2*((sigma[0]*major)**2+(sigma[1]*minor)**2))+0j
    if kind=='disk':
        z=np.pi*40*MAS*np.hypot(u,v)
        return np.divide(2*j1(z),z,out=np.ones_like(z),where=z!=0)+0j
    raise ValueError(kind)


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=170,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def main():
    get_mask=mask_coordinates()
    current=np.load(ROOT/'outputs'/'experiment.npz')['centres']
    crowded=current.copy();crowded[3]=current[2]+current[1]-current[0]+[.15,.06]
    cases=[
      ('triangle3','Synthetic triangle',np.array([[-2.4,-1.7],[2.2,-1.2],[-.6,2.4]]),.7,'synthetic','Minimal phase and one closure-phase check'),
      ('baseline5','Current five-hole control',current,.7,'synthetic; existing experiment','Regression anchor: well-separated peaks'),
      ('niriss7','NIRISS seven-hole centres',get_mask('NIRISS','g7'),.45,'AMICAL NIRISS/g7','21 baselines; structured reference layout'),
      ('eris9','ERIS nine-hole centres',get_mask('ERIS','g9_K'),.45,'AMICAL ERIS/g9_K','36 baselines; broader geometry coverage'),
      ('vampires17','VAMPIRES “g18”: 17 active centres',get_mask('VAMPIRES','g18'),.20,'AMICAL VAMPIRES/g18; one hole commented out','136 baselines; provenance needs verification'),
      ('crowded5','Five-hole overlap stress case',crowded,.7,'synthetic; move hole 4 in existing mask','Distinct baselines with overlapping supports')]
    configs=[]
    fig,axes=plt.subplots(3,4,figsize=(18,14),layout='constrained')
    for idx,(key,name,centres,diam,origin,purpose) in enumerate(cases):
        ax,uv=axes[idx//2,2*(idx%2):2*(idx%2)+2]
        b,all_b,minimum,closest=geometry(centres)
        nh=len(centres);nbl=len(b)
        for h,(x,y) in enumerate(centres):
            ax.add_patch(Circle((x,y),diam/2,fc='#087f8c',ec='none'))
            ax.text(x,y+diam/2+.12,str(h+1),ha='center',fontsize=7)
        ax.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2),xlabel='Pupil x [m]',ylabel='Pupil y [m]',title=f'{name}\nN={nh} · illustrative hole Ø {diam:.2f} m',aspect='equal')
        for x,y in all_b:
            uv.add_patch(Circle((x,y),diam,fc='#087f8c',ec='#087f8c',lw=.35,alpha=.13))
        uv.scatter(b[:,0],b[:,1],s=7,color='#076575',label='Selected orientation')
        uv.scatter(-b[:,0],-b[:,1],s=7,color='#e69f00',label='Conjugate')
        uv.scatter(0,0,s=20,color='black')
        if key=='crowded5':
            q=all_b[list(closest)];uv.plot(q[:,0],q[:,1],'r-',lw=2)
        uv.set(xlim=(-8,8),ylim=(-8,8),xlabel='λu [m]',ylabel='λv [m]',title=f'{nbl} baselines · min peak spacing {minimum:.3f} m\nspacing / (2 × hole Ø) = {minimum/(2*diam):.2f}',aspect='equal')
        ax.text(.02,.02,purpose,transform=ax.transAxes,fontsize=7,va='bottom',bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
        configs.append({'id':key,'name':name,'centres_m':centres.tolist(),'illustrative_hole_diameter_m':diam,
                        'hole_shape':'circle','origin':origin,'purpose':purpose,'n_holes':nh,'n_baselines':nbl,
                        'n_independent_closure_phases':int((nh-1)*(nh-2)/2),
                        'min_fourier_peak_spacing_m':minimum,'support_separation_ratio':minimum/(2*diam),
                        'instrument_fidelity':'centres-only test geometry; no claim of physical hole size, shape, orientation or vignetting'})
    fig.suptitle('Candidate NRM layouts and ideal Fourier support\nReference layouts use AMICAL centres; all hole sizes and circular shapes here are test choices',fontsize=17)
    save(fig,'01_mask_gallery')

    axis=(np.arange(257)-128)*(1.8/257);yy,xx=np.meshgrid(axis,axis,indexing='ij');r=.35
    circle=(xx**2+yy**2<=r*r).astype(float)
    ell=((xx/(r*np.sqrt(2)))**2+(yy/(r/np.sqrt(2)))**2<=1).astype(float)
    hex_r=np.sqrt(2*np.pi*r*r/(3*np.sqrt(3)))
    vertices=hex_r*np.stack([np.cos(np.arange(6)*np.pi/3),np.sin(np.arange(6)*np.pi/3)],axis=1)
    from matplotlib.path import Path as MPath
    hexagon=MPath(vertices).contains_points(np.stack([xx.ravel(),yy.ravel()],axis=1)).reshape(xx.shape).astype(float)
    clipped=circle*(xx<=.20)
    shapes=[('Circular hole',circle),('Equal-area hexagon',hexagon),('Equal-area 2:1 ellipse',ell),('Clipped circular hole',clipped)]
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for col,(name,pupil) in enumerate(shapes):
        corr=fftconvolve(pupil,pupil[::-1,::-1],mode='full');corr/=corr.max()
        axes[0,col].imshow(pupil,origin='lower',extent=[-.9,.9]*2,cmap='magma',vmin=0,vmax=1)
        axes[1,col].imshow(corr,origin='lower',extent=[-1.8,1.8]*2,cmap='magma',vmin=0,vmax=1)
        axes[0,col].set_title(name);axes[1,col].set_title('Normalised autocorrelation')
        for row in range(2):axes[row,col].set(xlim=(-.85,.85),ylim=(-.85,.85),xlabel='x or λΔu [m]',ylabel='y or λΔv [m]')
    fig.suptitle('Vary the hole shape separately from the mask layout\nIllustrative hard-edged apertures; each splodge shown for two identical holes',fontsize=16)
    save(fig,'02_hole_shapes')

    f=np.linspace(-8,8,401);by,bx=np.meshgrid(f,f,indexing='ij');u=bx/WL;v=by/WL
    sky=np.linspace(-45,45,401);sy,sx=np.meshgrid(sky,sky,indexing='ij');b,_,_,_=geometry(current)
    kinds=['point','binary','gaussian','disk']
    names=['Offset point: (+12, −6) mas','Binary: flux ratio 0.2, offset (+20, +10) mas',
           'Elliptical Gaussian: FWHM 16 × 8 mas, angle 30°','Uniform disk: diameter 40 mas']
    fig,axes=plt.subplots(4,3,figsize=(14,16),layout='constrained')
    for row,(kind,name) in enumerate(zip(kinds,names)):
        source,amp,phase=axes[row]
        source.set_facecolor('#161625')
        if kind=='point':source.scatter(12,-6,s=130,c='white',edgecolors='#e69f00')
        elif kind=='binary':source.scatter([0,20],[0,10],s=[150,30],c='white',edgecolors='#e69f00')
        elif kind=='gaussian':
            pa=np.deg2rad(30);maj=sx*np.cos(pa)+sy*np.sin(pa);mi=-sx*np.sin(pa)+sy*np.cos(pa)
            sig=np.array([16,8])/(2*np.sqrt(2*np.log(2)))
            source.imshow(np.exp(-.5*((maj/sig[0])**2+(mi/sig[1])**2)),extent=[-45,45]*2,origin='lower',cmap='magma')
        else:source.imshow((sx*sx+sy*sy<=20**2).astype(float),extent=[-45,45]*2,origin='lower',cmap='magma')
        source.set(xlim=(-45,45),ylim=(-45,45),aspect='equal',xlabel='Sky θx [mas]',ylabel='Sky θy [mas]',title=name)
        vis=source_visibility(kind,u,v)
        im=amp.imshow(abs(vis),origin='lower',extent=[-8,8]*2,cmap='magma',vmin=0,vmax=1);fig.colorbar(im,ax=amp,label='|V|')
        phase_limit=.25 if kind=='binary' else np.pi
        im=phase.imshow(np.ma.masked_where(abs(vis)<1e-3,np.angle(vis)),origin='lower',extent=[-8,8]*2,cmap='twilight',vmin=-phase_limit,vmax=phase_limit);fig.colorbar(im,ax=phase,label='arg V [rad]')
        for ax in (amp,phase):
            ax.scatter(b[:,0],b[:,1],marker='+',s=25,color='cyan');ax.scatter(-b[:,0],-b[:,1],marker='x',s=15,color='cyan')
            ax.set(xlabel='λu [m]',ylabel='λv [m]')
        amp.set_title('Exact normalised visibility amplitude');phase.set_title('Exact visibility phase; nulls masked')
    fig.suptitle('Analytic sky injections: true object visibilities before extraction\nCyan marks show the existing five-hole baseline locations; these are not recovery results',fontsize=16)
    save(fig,'03_analytic_sources')

    # Numerical consistency of the analytic truth functions, not extraction tests.
    checks={}
    for kind in kinds:
        z=source_visibility(kind,np.array(0.),np.array(0.))
        hermitian=np.max(abs(source_visibility(kind,-u,-v)-source_visibility(kind,u,v).conj()))
        checks[kind]={'V_zero_real':float(z.real),'V_zero_imag':float(z.imag),'hermitian_error':float(hermitian)}
        assert abs(z-1)<1e-14 and hermitian<1e-14
    # Closure uses b_ij+b_jk=b_ik and V_ij V_jk V_ik*.
    tri=current[[0,1,2]];tb=np.array([tri[1]-tri[0],tri[2]-tri[1],tri[2]-tri[0]])/WL
    tv=source_visibility('point',tb[:,0],tb[:,1]);cp=np.angle(tv[0]*tv[1]*tv[2].conj())
    checks['offset_point_triangle_closure_rad']=float(cp);assert abs(cp)<1e-14
    disk_null=jn_zeros(1,1)[0]*WL/(np.pi*40*MAS)
    checks['disk_40mas_first_null_baseline_m']=float(disk_null)
    checks['disk_first_null_amplitude']=float(abs(source_visibility('disk',np.array(disk_null/WL),np.array(0.))))
    assert checks['disk_first_null_amplitude']<1e-14
    tests=[
      {'id':'piston','truth':'c_ij = A sqrt(t_i t_j) exp[i(phi_i-phi_j)]; closure phase = 0 for a point source',
       'sweeps':{'flux_scale':[.1,1,10],'piston_radians':[0,.1,.5,1.5,3.1,-3.1],'individual_hole_intensity_throughput':[1,.7,.2]},
       'start_masks':['triangle3','baseline5'],'note':'Expected projection also includes cross-talk; compare to the analytically known coefficients and report that bias rather than fitting it away.'},
      {'id':'point_offset','truth':'V(u) = exp[-2 pi i u dot theta]; |V|=1; closure phase=0',
       'offset_pixels':[0,.1,.5,1,2],'position_angles_deg':[0,30,75],
       'note':'Offset the physical source using pupil tilt, not interpolating detector images.'},
      {'id':'binary','truth':'V(u) = (1 + r exp[-2 pi i u dot s])/(1+r); CP = arg(V_ij V_jk conj(V_ik))',
       'flux_ratios':[.01,.1,1],'separations_mas':[2,10,30,80],'position_angles_deg':[0,30,75],
       'note':'Add component intensities incoherently. Use exact visibility/closure, not a small-companion approximation; exclude phase at exact visibility zeros.'},
      {'id':'gaussian','truth':'V(u) = exp[-2 pi^2 u^T Sigma u]',
       'major_fwhm_mas':[4,12,30],'axis_ratios':[1,.5],'position_angles_deg':[0,30,75],
       'note':'Positive real visibility and zero closure phase; tests radial scale and orientation without visibility zeros.'},
      {'id':'disk','truth':'V(rho) = 2 J1(pi diameter rho)/(pi diameter rho), with V(0)=1',
       'diameters_mas':[15,30,50],'note':'Keep signed real V. Beyond a null phase can be pi and closure can be 0 or pi; phase is undefined at a zero.'}]
    catalog={'status':'candidate geometry and analytic truth definitions; no new injection/recovery sweep has run',
             'reference_commit':SHA,'wavelength_m':WL,'reference_image_pixel_scale_mas':6,
             'angle_convention':'angles measured anticlockwise from plot +x, not astronomical north-through-east PA',
             'mask_candidates':configs,'injection_candidates':tests,'analytic_consistency_checks':checks}
    (OUT/'candidates.json').write_text(json.dumps(catalog,indent=2)+'\n')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NRM injection/recovery candidates</title><style>body{font:17px/1.6 system-ui,sans-serif;max-width:1250px;margin:40px auto;padding:0 24px;background:#fafaf7;color:#23383f}h1{font-size:39px;line-height:1.15}h2{font-size:25px}img{width:100%}a{color:#087f8c}section{border-top:1px solid #d4dedb;padding:28px 0}.note{background:#e8f1ef;padding:20px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #d4dedb;padding:12px;text-align:left}</style><h1>Choose the tests before choosing the estimator</h1><p>Candidate NRM layouts, single-hole shapes and sky injections with analytic truth. This is a design gallery; no new injection/recovery sweep has run.</p><div class="note"><strong>First batch:</strong> the three-hole triangle and existing five-hole mask, with a centred point source, piston and throughput injections, an offset point, then a binary. Keep wavelength, sampling and total source flux explicit. Add denser masks and shape changes after the simple cases are understood.</div><section><h2>Six candidate layouts</h2><p>Three synthetic cases and three sets of reference hole centres from AMICAL. The illustrated circular hole shapes and sizes are test choices, not verified instrument geometry. AMICAL’s VAMPIRES entry “g18” contains 17 active centres and one commented-out centre.</p><img src="01_mask_gallery.png" alt="Six NRM layouts and Fourier supports"><p>Faint Fourier circles show ideal hard-circular-hole support, radius equal to hole diameter in baseline metres. Finite detector windows add tails beyond these circles. A spacing ratio below one indicates ideal support overlap, not exactly redundant baseline vectors.</p><a href="01_mask_gallery.pdf">Vector PDF</a></section><section><h2>Vary hole shape independently</h2><p>Start with circles. On a fixed layout, compare a hexagon, a 2:1 ellipse and a clipped hole. The first three have the same continuous area; the clipped hole does not. In recovery runs, hold incident flux or transmitted power explicitly fixed. These illustrations show hard edges; the current dLux prototype uses softened edges.</p><img src="02_hole_shapes.png" alt="Four hole shapes and their autocorrelations"><a href="02_hole_shapes.pdf">Vector PDF</a></section><section><h2>Analytic sky injections</h2><p>Offset point: unit amplitude and a known phase ramp. Binary: exact complex visibility and generally nonzero closure phase. Gaussian: smooth positive visibility attenuation. Disk: signed visibility lobes and exact zeros. Plot angles are measured anticlockwise from +x, not astronomical position angle. The binary phase panel uses a narrower colour scale to expose its signal.</p><img src="03_analytic_sources.png" alt="Analytic point binary Gaussian and disk visibilities"><a href="03_analytic_sources.pdf">Vector PDF</a></section><section><h2>What we compare</h2><p>The analytic object visibility at a baseline centre and the expected matched-filter coefficient are distinct targets: finite holes sample a range of spatial frequencies. Record both, and include the transfer function, finite image window and extraction weighting when predicting the coefficient. This prevents a known averaging effect from being mistaken for a coding error.</p><p>Report complex residuals, amplitude bias, wrapped phase and closure-phase errors. Near visibility zeros, retain the complex residual and mark phase undefined. Use an independent analytic renderer where available and refine its sampling separately.</p><p><a href="design.md">Test definitions and equations</a> · <a href="candidates.json">Machine-readable masks and proposed sweeps</a></p><p>Source: <a href="https://github.com/SAIL-Labs/AMICAL/blob/3cc75f51060192929d002defad53e0157445c7fd/src/amical/get_infos_obs.py">AMICAL 1.8.1 mask-coordinate table</a>.</p></section></html>'''
    (OUT/'index.html').write_text(page)
    print(json.dumps({'mask_summary':[{k:c[k] for k in ['id','n_holes','n_baselines','min_fourier_peak_spacing_m','support_separation_ratio']} for c in configs], 'analytic_checks':checks},indent=2))


if __name__=='__main__':main()
