"""Build the illustrated review from executed injection-recovery outputs."""
from pathlib import Path
import json,html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/injection_recoveries'
IDS=['vampires_7h','vampires_9h','vampires_18hNudged','niriss']
NAMES=['VAMPIRES 7','VAMPIRES 9','VAMPIRES 18 nudged','NIRISS AMI']
metrics=[json.loads((OUT/m/'metrics.json').read_text()) for m in IDS]
sampling=[json.loads((OUT/m/'sampling.json').read_text()) for m in IDS]
data=[np.load(OUT/m/'recovery.npz') for m in IDS]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for offset,key,label,color in [(-.17,'ours','JAX/dLux','#147e98'),(.17,'amical','AMICAL core','#cb651f')]:
    x=np.arange(4)+offset
    axs[0].bar(x,[m['cases'][1][key]['max_complex_error'] for m in metrics],.32,label=label,color=color)
    axs[1].bar(x,[m['cases'][7][key]['max_complex_error'] for m in metrics],.32,label=label,color=color)
    axs[2].bar(x,[m['cases'][7][key]['max_closure_error_deg'] for m in metrics],.32,label=label,color=color)
for ax,title,ylabel in zip(axs,['Offset point','Binary: f=0.1, 0.75 λ/Bmax, 37°','Same binary: closure phase'],
                          ['max |V − analytic V|','max |V − analytic V|','max wrapped error [deg]']):
    ax.set_xticks(range(4),NAMES,rotation=25,ha='right');ax.set(title=title,ylabel=ylabel,yscale='log');ax.grid(axis='y',alpha=.2)
axs[0].legend(fontsize=8)
fig.suptitle('Independent analytic injections · simple full-splodge projection versus AMICAL fft core',fontsize=14)
save(fig,'00_summary')

fig,axs=plt.subplots(4,3,figsize=(14,12),layout='constrained')
for row,(m,d,name) in enumerate(zip(metrics,data,NAMES)):
    for v,label,style in [(d['truth'][1],'Analytic','k-'),(d['recovered'][1],'JAX/dLux','o'),(d['amical'][1],'AMICAL core','x')]:
        axs[row,0].plot(abs(v)**2,style,ms=3,label=label)
        axs[row,1].plot(np.angle(v)*180/np.pi,style,ms=3)
        tr=d['triangles'];cp=np.angle(v[tr[:,0]]*v[tr[:,1]]*v[tr[:,2]].conj())*180/np.pi
        axs[row,2].plot(cp,style,ms=2)
    axs[row,0].set(ylabel=name+'\n|V|²',xlabel='Baseline index')
    axs[row,1].set(ylabel='phase [deg]',xlabel='Baseline index')
    axs[row,2].set(ylabel='closure phase [deg]',xlabel='Triangle index')
    for ax in axs[row]:ax.grid(alpha=.2)
axs[0,0].legend(fontsize=8)
fig.suptitle('Offset point: injected offset (0.35, 0.21) λ/Bmax · analytic |V|²=1 and closure phase=0',fontsize=14)
save(fig,'05_offset_points')

fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
for k,key,label,style in [(0,'ours','JAX/dLux','o'),(1,'amical','AMICAL core','s')]:
    dx=[];dy=[];fr=[]
    for m in metrics:
        f=m['binary_fit'];v=f[key];truth=f['injected_offset_mas']
        dx.append(v['dx_mas']-truth[0]);dy.append(v['dy_mas']-truth[1]);fr.append(100*(v['flux_ratio']/.1-1))
    for ax,values in zip(axs,[dx,dy,fr]):ax.plot(range(4),values,style+'-',label=label)
for ax,title,ylabel in zip(axs,['Recovered x offset','Recovered y offset','Recovered companion/primary flux ratio'],['error [mas]','error [mas]','relative error [%]']):
    ax.axhline(0,color='.5',lw=.7);ax.set_xticks(range(4),NAMES,rotation=25,ha='right');ax.set(title=title,ylabel=ylabel);ax.grid(alpha=.2)
axs[0].legend(fontsize=8)
fig.suptitle('Fit to analytic baseline-centre binary model · f=0.1, separation=0.75 λ/Bmax, angle=37°',fontsize=14)
save(fig,'06_parameter_recovery')

fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for key,label in [('float32_vs_float64_max_change','float32 → float64 (fixed fields)'),
                  ('pupil_512_to_1024_max_change','512 → 1024 pupil samples')]:
    axs[0].semilogy([m['validation'][key] for m in metrics],'o-',label=label)
for key,label in [('twice_field_of_view_max_change','double field of view'),('half_pixel_pitch_same_field_max_change','half detector pitch, same field')]:
    axs[0].semilogy([max(s[key],1e-16) for s in sampling],'o-',label=label)
axs[0].set_xticks(range(4),NAMES,rotation=25,ha='right');axs[0].set(title='Numerical controls',ylabel='max change in complex V');axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
for m,name in zip(metrics,NAMES):
    c=[c for c in m['cases'] if c.get('ratio')==.1 and c.get('angle_deg')==37.]
    axs[1].plot([x['separation_lambda_over_bmax'] for x in c],[x['isolated_splodge_gains'][1] for x in c],'o-',label=name)
axs[1].set(title='Analytic isolated-splodge attenuation',xlabel='Companion separation [λ/Bmax]',ylabel='G(s): single-hole envelope overlap');axs[1].legend(fontsize=8);axs[1].grid(alpha=.2)
fig.suptitle('Diagnosing estimator response separately from numerical precision',fontsize=14)
save(fig,'07_numerical_controls')

rows=''.join(f'<tr><td>{name}</td><td>{m["cases"][1]["ours"]["max_complex_error"]:.3g}</td>'
             f'<td>{m["cases"][7]["ours"]["max_complex_error"]:.3g}</td>'
             f'<td>{m["cases"][7]["ours"]["max_closure_error_deg"]:.3g}°</td>'
             f'<td>{m["cases"][7]["amical"]["max_complex_error"]:.3g}</td>'
             f'<td>{m["binary_fit"]["ours"]["flux_ratio"]:.6f}</td></tr>' for m,name in zip(metrics,NAMES))
numrows=''.join(f'<tr><td>{name}</td><td>{m["validation"]["float32_vs_float64_max_change"]:.3g}</td>'
    f'<td>{m["validation"]["pupil_512_to_1024_max_change"]:.3g}</td><td>{s["twice_field_of_view_max_change"]:.3g}</td>'
    f'<td>{s["half_pixel_pitch_same_field_max_change"]:.3g}</td></tr>' for m,s,name in zip(metrics,sampling,NAMES))
panels=''
for m,name in zip(IDS,NAMES):
    panels+=f'<section id="{m}"><h2>{name}</h2>'
    for stem,caption in [('01_process','Pupil → independently generated interferogram → Fourier splodges → recovered complex visibility.'),
            ('02_analytic_comparison','Unequal binary: analytic squared visibility, phase and closure phase, with signed residuals below.'),
            ('03_binary_sweep','24 binaries: four separations, three angles and two flux ratios. Squares show AMICAL fft-core results.'),
            ('04_diagnostics','Continuous templates, fixed-envelope controls and a joint diagnostic solve isolate different errors. The joint result is only for the fixed-envelope control, not the physical binary.')]:
        panels+=f'<figure><img loading="lazy" src="{m}/{stem}.png"><figcaption>{caption} <a href="{m}/{stem}.svg">SVG</a></figcaption></figure>'
    panels+=f'<p><a href="{m}/metrics.json">All injections and metrics</a> · <a href="{m}/recovery.npz">Numerical arrays</a> · <a href="{m}/sampling.json">Sampling controls</a></p></section>'

report='''<!doctype html><html lang="en"><meta charset="utf-8"><title>NRM point and binary injection recoveries</title>
<style>body{font:17px/1.6 system-ui,sans-serif;color:#18323e;max-width:1200px;margin:40px auto;padding:0 24px;background:#fafcfd}
h1,h2,h3{line-height:1.25}h2{margin-top:48px}a{color:#126787}figure{margin:24px 0;background:white;padding:12px;border:1px solid #dbe4e7;border-radius:8px}
img{max-width:100%;height:auto}figcaption{font-size:15px;color:#425b66}table{border-collapse:collapse;width:100%;background:white;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid #dbe4e7}
.finding{padding:16px 20px;background:#fff1d5;border-left:4px solid #bb7a0c}pre{padding:14px;background:#eaf0f3;white-space:pre-wrap}nav a{display:inline-block;margin:5px 15px 5px 0}li{margin:6px 0}code{background:#eaf0f3}</style>
<h1>Point-source and binary injection recoveries</h1>
<p>30 October 2026 · 108 deterministic injections · VAMPIRES SAM-7, SAM-9, nudged SAM-18 and JWST/NIRISS AMI. SPHERE remains on hold.</p>
<p class="finding"><b>The simple matched projection shows measurable systematic errors.</b>
The independently generated physical sources expose both inter-baseline/DC cross-talk and attenuation across finite splodges.
Pupil refinement improves numerical agreement but does not remove the main biases. These results validate the diagnostic experiment, not a science-ready extraction pipeline.</p>
<nav><a href="#setup">Experiment and analytic definitions</a><a href="#point">Point sources</a><a href="#precision">Numerical controls</a><a href="#amical">AMICAL scope</a>
<a href="#vampires_7h">SAM-7</a><a href="#vampires_9h">SAM-9</a><a href="#vampires_18hNudged">SAM-18</a><a href="#niriss">NIRISS</a></nav>
<figure><img src="00_summary.png"><figcaption>Errors are against analytic visibility at each baseline centre. AMICAL is a secondary comparison, not the truth reference.</figcaption></figure>
<table><tr><th>Mask</th><th>Offset point max |ΔV|</th><th>Example binary max |ΔV|</th><th>Binary max |ΔCP|</th><th>AMICAL binary max |ΔV|</th><th>Recovered flux ratio (truth 0.1)</th></tr>ROWS</table>
<p>The example binary has separation 0.75 λ/Bmax and angle 37° counter-clockwise from +x. Phase errors are wrapped into ±180°.</p>
<h2 id="setup">Independent injection and analytic truth</h2>
<p>Geometry comes from the <a href="../geometry_review/index.html">reviewed source catalogue</a>. VAMPIRES uses circular diameters 1.000, 0.640 and 0.324 m;
NIRISS uses 0.82 m flat-to-flat hexagons in the reviewed as-built V2/V3 frame. The model accepts centres, per-hole sizes, circle/hexagon shapes and vertex angles, with no instrument-name branch in extraction.</p>
<p>The injection uses a continuous circular-aperture Airy amplitude, or an independent polygon boundary integral for hexagons.
Each source is a genuinely displaced complete PSF, including its single-hole envelope; mutually incoherent intensities are added.
The reference hexagon transform was checked against independent area quadrature. Extraction uses dLux propagation of sampled pupils and JAX Fourier matched projections.</p>
<pre>b_ij = r_j − r_i
V(b) = Σ_s f_s exp[−2πi b·α_s / λ] / Σ_s f_s
V_binary(b) = [1 + f exp(−2πi b·s / λ)] / (1 + f)
|V_binary|² = [1 + f² + 2f cos(2π b·s / λ)] / (1 + f)²
CP_ijk = arg[V_ij V_jk conj(V_ik)]

I(θ) = Σ_s f_s |A(θ−α_s) Σ_h exp[−2πi r_h·(θ−α_s)/λ]|²
K_ij = FFT[E_i conj(E_j)]
c_ij = Σ conj(K_ij) FFT[I] / Σ |K_ij|²</pre>
<p><b>Normalisation:</b> all injected frames share one fixed image scale. We divide each baseline coefficient by the centred-point reference coefficient and by the known injected total flux.
Thus these are simulated calibrator-referenced visibilities with known incident flux, not a demonstrated photometric estimator.
No individual image is renormalised by its captured field flux. The centred calibrator therefore has V=1 by construction; it is not an independent accuracy test.</p>
<ul><li>Three point cases: centred, offset by (0.35, 0.21) λ/Bmax, and centred with 2.5× flux.</li>
<li>24 binaries per mask: flux ratio 0.1 or 1; separation 0.25, 0.75, 1.5 or 3 λ/Bmax; angle 0°, 37° or 83°.</li>
<li>VAMPIRES: λ=750 nm, 256² image, 6 mas/pixel. NIRISS: λ=4.3 μm, 128² image, 65 mas/pixel. These are declared monochromatic simulation settings, not bandpass integrations or epoch calibrations.</li>
<li>Float64; 512² pupil, with 1024² checks on five cases per mask. Detector samples are pixel-centre values, not pixel-area integrals.</li>
<li>No noise, atmosphere, instrumental pistons, polarisation, bandpass smearing, centring procedure or triple-differential calibration in this first suite.</li></ul>
<h2 id="point">Point sources expose non-trivial bias</h2>
<figure><img loading="lazy" src="05_offset_points.png"><figcaption>The offset point should have unit visibility amplitude, the known linear phase ramp, and zero closure phase. The centred and 2.5× cases separately check the reference and linear flux response.</figcaption></figure>
<h2>Binary parameter recovery</h2>
<figure><img loading="lazy" src="06_parameter_recovery.png"><figcaption>Unweighted fits of the analytic complex-visibility binary model to one unequal-binary case, using four independent starts.
The injected absolute origin is known; no translation nuisance parameter is fitted. Fits to analytic truth itself recover the injected parameters.
These are deterministic biases, not uncertainty estimates or a demonstrated general binary-search algorithm.</figcaption></figure>
<h2>Why a full matched splodge is not a baseline-centre sample</h2>
<p>Even an isolated splodge has a source-offset response under the current projection. For identical holes, the analytic expectation is:</p>
<pre>G(α) = Σ_θ |A(θ)|² |A(θ−α)|² / Σ_θ |A(θ)|⁴
V_isolated(b) = Σ_s f_s G(α_s) exp[−2πi b·α_s/λ] / Σ_s f_s</pre>
<p>G is evaluated on the declared detector grid using the continuous aperture formula. It describes an isolated splodge and does not include leakage from other baselines or DC.
The complete continuous-template projection includes those contributions. A fixed-envelope diagnostic holds A(θ) fixed while injecting the analytic fringe coefficients;
its remaining projection error isolates leakage. A joint fit of DC plus all sine/cosine terms recovers those <em>control</em> coefficients to about 10⁻¹⁴.
That solve does not establish exact recovery for displaced physical binaries.</p>
<h2 id="precision">Numerical controls</h2>
<figure><img loading="lazy" src="07_numerical_controls.png"><figcaption>Left: fixed-field float32/64 extraction on all cases; pupil, field-of-view and detector-pitch checks on five declared cases.
Right: expected isolated-splodge companion attenuation, independent of AMICAL.</figcaption></figure>
<table><tr><th>Mask</th><th>float32 ↔ 64</th><th>Pupil 512 ↔ 1024</th><th>Double field</th><th>Half pixel pitch</th></tr>NUMROWS</table>
<p>Entries are maximum absolute changes in complex V. Field/pitch controls use continuous-aperture templates to avoid mixing pupil rasterisation with detector effects.
One refinement is a sensitivity check, not a formal convergence proof. Geometry errors and instrumental effects are not included.</p>
<p>Near binary visibility nulls, phase is ill-conditioned. Metrics omit baseline phases with analytic |V|≤10⁻³ and closure phases involving any such baseline;
complex-V and V² errors retain every baseline. Values just above that threshold can still have large phase errors, so the complex-error plots are the safer diagnostic.</p>
<h2 id="amical">AMICAL as a separate sanity check</h2>
<p>We execute the unmodified function definitions from
<a href="https://github.com/SAIL-Labs/AMICAL/tree/3cc75f51060192929d002defad53e0157445c7fd">AMICAL 1.8.1, pinned commit 3cc75f5</a>:
make_mf, FFT peak construction, weight normalisation, overlap correction, image FFT, complex-visibility extraction and bispectrum calculation.
This extends the earlier helper-only comparison. Geometry, wavelength and pixel-scale lookups are supplied explicitly to use the exact same reviewed inputs.</p>
<p><b>Scope:</b> this is the AMICAL extraction core, not the full extract_bs/calibrate workflow: FITS metadata, correlated-noise debiasing, covariance and uncertainties are excluded.
The pinned functions are loaded by AST to avoid installing unrelated I/O dependencies. Settings are peakmethod=fft, cutoff=10⁻⁴ and one wavelength.
This FFT method uses compact interpolated peak weights; it does not model our finite circular/hexagonal holes in the same way as the dLux kernels.</p>
<p>AMICAL's Fourier side is conjugated into our baseline convention. Main plots correct the known half-pixel FFT origin difference before the AMICAL extraction;
native-origin results are also retained in the arrays and their differences recorded. Both methods use the same external point-reference/known-flux normalisation.
The AMICAL bispectra were independently checked against its extracted complex visibilities. None of its settings have been used to tune our estimator.</p>
<p>For the representative unequal binary, AMICAL's compact weights are closer to baseline-centre analytic values.
That is evidence about the response of these two estimators under these noiseless injections, not an endorsement of an end-to-end pipeline or evidence about on-sky performance.</p>
PANELS
<h2>Reproduce and inspect</h2>
<p><a href="summary.json">Summary metrics</a> · <a href="../../examples/injection_recoveries.py">Main experiment</a> ·
<a href="../../examples/analytic_injections.py">Independent injection formulas</a> · <a href="../../examples/amical_recovery_adapter.py">AMICAL adapter</a></p>
<pre>PYTHONPATH=src python examples/injection_recoveries.py
python examples/check_injection_sampling.py
python examples/summarize_recoveries.py
PYTHONPATH=src python -m unittest discover -s tests -v</pre>
<p>Source geometry provenance remains in the earlier review. All four mask runs and numerical controls are saved; SPHERE has not been run.</p></html>'''
report=report.replace('ROWS',rows,1).replace('NUMROWS',numrows).replace('PANELS',panels)
(OUT/'index.html').write_text(report)
(OUT/'summary.json').write_text(json.dumps({name:dict(validation=m['validation'],sampling=s,binary_fit=m['binary_fit'],
    offset_point=m['cases'][1],example_binary=m['cases'][7],number_of_injections=len(m['cases']))
    for name,m,s in zip(IDS,metrics,sampling)},indent=2)+'\n')
print('Report saved:',OUT/'index.html')
