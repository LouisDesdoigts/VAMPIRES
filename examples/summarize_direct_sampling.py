"""Render all three methods against the same analytic injection truths."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/direct_sampling'
IDS=['vampires_7h','vampires_9h','vampires_18hNudged','niriss']
NAMES=['VAMPIRES 7','VAMPIRES 9','VAMPIRES 18 nudged','NIRISS AMI']
METHODS={'direct':('Exact-frequency DFT','#148651','o'),
         'splodge':('Current splodge projection','#167b98','s'),
         'amical':('AMICAL fft core','#cd601c','x')}
metrics=[json.loads((OUT/m/'metrics.json').read_text()) for m in IDS]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for ii,(key,(label,color,marker)) in enumerate(METHODS.items()):
    x=np.arange(4)+(ii-1)*.24
    for col,selector in enumerate([lambda m:m['cases'][1][key]['max_complex_error'],
                                   lambda m:m['cases'][7][key]['max_complex_error'],
                                   lambda m:max(c[key]['max_complex_error'] for c in m['cases'] if c['kind']=='binary')]):
        axs[col].bar(x,[selector(m) for m in metrics],.22,label=label,color=color)
for ax,title in zip(axs,['Offset point','Example binary: f=0.1, 0.75 λ/Bmax, 37°','Worst of all 24 binaries']):
    ax.set_xticks(range(4),NAMES,rotation=25,ha='right');ax.set(title=title,ylabel='max |V recovered − analytic V|',yscale='log');ax.grid(axis='y',alpha=.2)
axs[0].legend(fontsize=7)
fig.suptitle('Same saved images and normalisation · direct Fourier sampling versus both existing extractions',fontsize=14)
save(fig,'00_summary')

fig,axs=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for key,(label,color,marker) in METHODS.items():
    dx=[];dy=[];fr=[]
    for m in metrics:
        f=m['binary_fit'];v=f[key];truth=f['injected_offset_mas']
        dx.append(v['dx_mas']-truth[0]);dy.append(v['dy_mas']-truth[1]);fr.append(100*(v['flux_ratio']/.1-1))
    for ax,values in zip(axs,[dx,dy,fr]):ax.plot(values,marker+'-',color=color,label=label)
for ax,title,ylabel in zip(axs,['Binary x offset','Binary y offset','Companion/primary flux ratio'],['error [mas]','error [mas]','relative error [%]']):
    ax.axhline(0,color='.5',lw=.6);ax.set_xticks(range(4),NAMES,rotation=25,ha='right');ax.set(title=title,ylabel=ylabel);ax.grid(alpha=.2)
axs[0].legend(fontsize=7);fig.suptitle('Same analytic binary fit and four starting points · f=0.1, 0.75 λ/Bmax, 37°',fontsize=14)
save(fig,'05_binary_fit')

fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for m,name in zip(metrics,NAMES):
    ix=m['control_indices'];base=max(m['cases'][k]['direct']['max_complex_error'] for k in ix)
    vals=[base,m['controls']['field_2x']['max_error_vs_truth'],m['controls']['field_4x']['max_error_vs_truth']]
    axs[0].loglog([1,2,4],vals,'o-',label=name)
    axs[1].semilogy([0,1],[base,m['controls']['pitch_half']['max_error_vs_truth']],'o-',label=name)
axs[0].set_xticks([1,2,4],['1×','2×','4×']);axs[0].set(xlabel='Image width at fixed pixel pitch',ylabel='max |V − analytic| over five cases',title='Direct sampling: field-of-view sensitivity');axs[0].legend(fontsize=8)
axs[0].xaxis.set_minor_locator(NullLocator())
axs[1].set_xticks([0,1],['Original pitch','Half pitch']);axs[1].set(ylabel='max |V − analytic| over five cases',title='Fixed field, finer detector sampling');axs[1].legend(fontsize=8)
for ax in axs:ax.grid(alpha=.2)
fig.suptitle('Additional controls only: the headline comparisons use the original unchanged fields',fontsize=14)
save(fig,'06_field_controls')

summary={}
for m,name in zip(metrics,NAMES):
    informative=[c for c in m['cases'] if c['name'] not in ['centred_point','scaled_point']]
    summary[m['mask']]=dict(name=name,number_of_injections=len(m['cases']),
        direct_lower_error_count_vs_splodge=sum(c['direct']['max_complex_error']<c['splodge']['max_complex_error'] for c in informative),
        direct_lower_error_count_vs_amical=sum(c['direct']['max_complex_error']<c['amical']['max_complex_error'] for c in informative),
        informative_cases=len(informative),example_binary={key:m['cases'][7][key] for key in METHODS},
        offset_point={key:m['cases'][1][key] for key in METHODS},
        worst_binary={key:max(c[key]['max_complex_error'] for c in m['cases'] if c['kind']=='binary') for key in METHODS},
        binary_fit=m['binary_fit'],validation=m['validation'],controls=m['controls'])
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
rows=''.join('<tr><td>'+name+'</td>'+''.join(f'<td>{m["cases"][7][key]["max_complex_error"]:.4g}</td>' for key in METHODS)+
    f'<td>{m["cases"][7]["direct"]["max_closure_error_deg"]:.4g}°</td><td>{m["binary_fit"]["direct"]["flux_ratio"]:.7f}</td></tr>' for m,name in zip(metrics,NAMES))
controlrows=''.join(f'<tr><td>{name}</td><td>{m["validation"]["float32_vs_float64_max_change"]:.3g}</td>'
    f'<td>{max(m["cases"][k]["direct"]["max_complex_error"] for k in m["control_indices"]):.3g}</td>'
    f'<td>{m["controls"]["field_2x"]["max_error_vs_truth"]:.3g}</td><td>{m["controls"]["field_4x"]["max_error_vs_truth"]:.3g}</td></tr>' for m,name in zip(metrics,NAMES))
counts=''.join(f'<li>{v["name"]}: lower maximum complex-V error in <b>{v["direct_lower_error_count_vs_splodge"]}/{v["informative_cases"]}</b> cases versus the splodge projection, '
    f'and <b>{v["direct_lower_error_count_vs_amical"]}/{v["informative_cases"]}</b> versus AMICAL.</li>' for v in summary.values())
panels=''
for mask,name in zip(IDS,NAMES):
    panels+=f'<section id="{mask}"><h2>{name}</h2>'
    for stem,caption in [('01_offset_point','Offset point: analytic |V|²=1, known phase ramp and zero closure phase. Residuals for all three methods appear below.'),
        ('02_binary','Unequal binary example: analytic V², phase and closure phase with all three recoveries and their residuals.'),
        ('03_sweep','All 24 binaries: separate panels for flux ratios 0.1 and 1; three orientations at each separation. No cases selected out of complex-V or V² metrics.'),
        ('04_sampling','Exact sample locations within FFT pixels, selected numerical controls and all 27 original-field injection errors.')]:
        panels+=f'<figure><img loading="lazy" src="{mask}/{stem}.png"><figcaption>{caption} <a href="{mask}/{stem}.svg">SVG</a></figcaption></figure>'
    panels+=f'<p><a href="{mask}/metrics.json">Metrics and input hashes</a> · <a href="{mask}/comparison.npz">Numerical arrays</a> · <a href="../injection_recoveries/{mask}/01_process.png">Pupil, interferogram and Fourier-plane process plot</a></p></section>'

report='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Exact-baseline Fourier injection recoveries</title>
<style>body{font:17px/1.6 system-ui,sans-serif;color:#18323e;max-width:1200px;margin:40px auto;padding:0 24px;background:#fafcfd}h1,h2,h3{line-height:1.25}h2{margin-top:48px}a{color:#126787}figure{margin:24px 0;background:white;padding:12px;border:1px solid #dbe4e7;border-radius:8px}img{max-width:100%;height:auto}figcaption{font-size:15px;color:#425b66}table{border-collapse:collapse;width:100%;background:white;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid #dbe4e7}pre{padding:14px;background:#eaf0f3;white-space:pre-wrap}nav a{display:inline-block;margin:5px 15px 5px 0}li{margin:6px 0}.note{padding:16px 20px;background:#e7f2ed;border-left:4px solid #148651}</style>
<h1>Exact-baseline Fourier sampling</h1>
<p>108 unchanged point/binary images · VAMPIRES SAM-7, SAM-9, nudged SAM-18 and JWST/NIRISS AMI · SPHERE excluded.</p>
<p class="note">Direct evaluation samples the image Fourier transform at each exact baseline frequency, then divides by the centred point-reference transform at that same frequency.
The current splodge projection and AMICAL FFT core were rerun on the identical images and checked against their saved outputs. Headline results retain the original fields of view and normalisation.</p>
<nav><a href="#method">Definition</a><a href="#controls">Numerical controls</a><a href="#vampires_7h">SAM-7</a><a href="#vampires_9h">SAM-9</a><a href="#vampires_18hNudged">SAM-18</a><a href="#niriss">NIRISS</a></nav>
<figure><img src="00_summary.png"><figcaption>Analytic baseline-centre visibility is the reference for all methods. The right panel includes the worst error among every binary, not just the representative example.</figcaption></figure>
<h2>Representative unequal binary</h2><p>Flux ratio 0.1; separation 0.75 λ/Bmax; angle 37° counter-clockwise from +x.</p>
<table><tr><th>Mask</th><th>Direct max |ΔV|</th><th>Splodge max |ΔV|</th><th>AMICAL max |ΔV|</th><th>Direct max |ΔCP|</th><th>Direct fitted flux ratio</th></tr>__ROWS__</table>
<ul>__COUNTS__</ul><p>Counts cover the offset point and 24 binaries per mask. The centred reference and its flux-scaled duplicate are excluded from this tally because reference division makes them trivial.</p>
<p>Direct sampling substantially reduces the splodge-projection bias for SAM-7, SAM-9 and NIRISS, but is not a universal improvement at the original field size. SAM-18 remains worse than AMICAL in every informative case, and NIRISS has mixed results against AMICAL. The separate field-size controls below identify truncation as the dominant remaining effect in the selected cases: adding actual PSF coverage reduces errors strongly, whereas halving pixel pitch at fixed field changes them little. These controls do not demonstrate convergence to machine precision.</p>
<figure><img loading="lazy" src="05_binary_fit.png"><figcaption>Same unweighted analytic complex-visibility fit, bounds and four starting points as before. The source origin is known. These are deterministic biases without error bars, not a noisy binary-search validation.</figcaption></figure>
<h2 id="method">What changed</h2>
<pre>θ_x = (pixel_x − (nx−1)/2) Δθ_x
θ_y = (pixel_y − (ny−1)/2) Δθ_y
u_b = (r_j − r_i) / λ

D_b = (1/√(nx ny)) Σ_yx I[y,x] exp[−2πi u_b·θ_yx]
V̂_b = D_b(science) / D_b(centred reference) / injected incident-flux ratio

V_true(b) = Σ_s f_s exp[−2πi b·α_s/λ] / Σ_s f_s
CP_ijk = arg[V_ij V_jk conj(V_ik)]</pre>
<p>There is no rounding to FFT bins, interpolation, splodge integration or pupil rasterisation in the direct sampler.
It uses separable JAX contractions, supports batches and rectangular pixels, and keeps frequencies and pixel scale as zodiax array leaves.
Sampling is exact for the finite discrete image, not for an infinite continuous image.</p>
<p>For a shift-invariant noiseless image with complete spatial coverage, D(u)=H(u)V(u), so dividing by the full reference H(u) gives V(u),
even if contributions from different pupil pairs overlap at that frequency. This does not require isolated-baseline kernel deblending.
Finite image windows, sampling/aliasing and inaccurate reference PSFs can break that equality in practice.</p>
<h2>What stayed fixed</h2>
<ul><li>Exactly the same saved continuous-aperture physical images and analytic truths: three point cases and 24 binaries per mask.</li>
<li>VAMPIRES: 750 nm, 256² images, 6 mas/pixel. NIRISS: 4.3 μm, 128² images, 65 mas/pixel. Same source-backed circles/hexagons and hole coordinates.</li>
<li>Known incident-flux normalisation and a noiseless centred point reference for all three methods. No per-image captured-flux normalisation or recentering.</li>
<li>Current splodge estimator: same dLux 512² pupil, full kernels and independent projections. AMICAL: same pinned FFT-core functions, reviewed geometry, cutoff 10⁻⁴ and one wavelength.</li>
<li>AMICAL Fourier side and half-pixel origin aligned as before. This remains its extraction core, not full extract_bs/calibrate, covariance or noise-debiasing validation.</li></ul>
<p>The <a href="../injection_recoveries/index.html">previous report</a> retains the independent injection formulas, original diagnostics and full AMICAL scope.
Input-array and metadata hashes are saved in each new metrics file. Recomputed splodge and AMICAL outputs are asserted equal to their previous arrays.</p>
<h2 id="controls">Residual error and field of view</h2>
<figure><img loading="lazy" src="06_field_controls.png"><figcaption>Additional controls use five predeclared injections per mask: centred/offset point, the example binary and the wide unequal/equal binaries.
Increasing image width adds actual PSF coverage; this is not zero-padding. Half-pitch controls retain the original physical field.</figcaption></figure>
<table><tr><th>Mask</th><th>float32↔64 change, all cases</th><th>Original-field error, five cases</th><th>2× field error</th><th>4× field error</th></tr>__CONTROLROWS__</table>
<p>Entries use maximum absolute complex-V error, except the precision column which measures a change between precision settings.
The numerical controls are deliberately separate from the unchanged headline comparisons. A finite-window DFT can retain truncation leakage despite exact frequency evaluation.</p>
<p>Reference amplitudes relative to Fourier DC are recorded so small denominators are visible. No denominator clipping, regularisation or baseline exclusion was used.
Phase errors are wrapped; baseline phases with analytic |V|≤10⁻³ and closure triangles touching those baselines are omitted from phase metrics only.
All baselines remain in complex-V and V² errors; phase near visibility nulls can remain ill-conditioned above that threshold.</p>
<p>No noise, detector pixel-area integration, finite bandwidth, atmospheric/instrumental aberrations, polvis or triple-differential calibration is included.
This experiment tests deterministic estimator bias. It does not establish the best estimator variance or calibrator robustness for real observations.</p>
__PANELS__
<h2>Reproduce</h2><pre>PYTHONPATH=src python examples/compare_direct_sampling.py
python examples/summarize_direct_sampling.py
PYTHONPATH=src python -m unittest discover -s tests -v</pre>
<p><a href="summary.json">Summary metrics</a> · <a href="../../src/nrm_splodge/direct.py">Direct JAX sampler</a> · <a href="../../examples/compare_direct_sampling.py">Experiment</a></p></html>'''
for k,v in {'__ROWS__':rows,'__COUNTS__':counts,'__CONTROLROWS__':controlrows,'__PANELS__':panels}.items():report=report.replace(k,v)
(OUT/'index.html').write_text(report)
print(json.dumps({k:{x:v[x] for x in ['direct_lower_error_count_vs_splodge','direct_lower_error_count_vs_amical','worst_binary']} for k,v in summary.items()},indent=2))
print('Report:',OUT/'index.html')
