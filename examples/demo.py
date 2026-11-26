"""Generate the inspectable NRM experiment and its figure gallery.

Run from the project root: PYTHONPATH=src python examples/demo.py
"""
from pathlib import Path
import json
import platform
import importlib.metadata
import html
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from nrm_splodge import NRMModel, SplodgeExtractor, image_fft

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                    "axes.spines.top": False, "axes.spines.right": False,
                    "figure.facecolor": "#fafaf7", "axes.facecolor": "#fafaf7",
                    "savefig.facecolor": "#fafaf7", "axes.titlepad": 10})
CENTRES = np.array([[.18604924, -2.63696755], [2.32210473, -2.48195921],
                    [-2.60558865, -.26909803], [1.86198217, 1.68939950],
                    [-2.47439406, 1.88288245]])
PISTONS = jnp.array([0., .45, -.72, 1.10, -.35])
gallery = []


def save(fig, name, title, caption):
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    gallery.append((name, title, caption))
    print(f"Saved {name}", flush=True)


def main():
    model = NRMModel(CENTRES)
    pupils = model.pupils()
    fields = model.fields()
    extractor = SplodgeExtractor(fields, model.pairs)
    image = model.image(PISTONS, fields)
    flat_image = model.image(jnp.zeros(5), fields)
    result = eqx.filter_jit(lambda ex, im: ex.extract(im))(extractor, image)
    coeff = np.asarray(result["coefficients"])
    pairs = np.asarray(model.pairs)
    expected = np.exp(1j * (np.asarray(PISTONS)[pairs[:, 0]] - np.asarray(PISTONS)[pairs[:, 1]]))
    labels = [f"{i+1}–{j+1}" for i, j in pairs]
    b = np.asarray(model.baselines)
    spectrum = np.asarray(image_fft(image))
    kernels = np.asarray(extractor.kernels)
    n = image.shape[-1]
    delta = float(np.asarray(model.image_grid.d)[0])
    wl = float(model.wavelength)
    freq = np.fft.fftshift(np.fft.fftfreq(n, delta)) * wl
    step = freq[1] - freq[0]
    fextent = [freq[0]-step/2, freq[-1]+step/2]*2
    mas = np.asarray(model.image_grid.coordinates[0, 0]) * (180*3600*1000/np.pi)
    iextent = [mas[0]-3, mas[-1]+3]*2
    yy, xx = np.meshgrid(freq, freq, indexing="ij")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    a = np.asarray(pupils)
    ax[0].imshow(a.sum(0), extent=[-4.25,4.25]*2, origin="lower", cmap="magma")
    phase_map = np.sum(a * np.asarray(PISTONS)[:, None, None], axis=0) / np.maximum(a.sum(0), 1e-30)
    phase_map = np.ma.masked_where(a.sum(0)<1e-5, phase_map)
    im = ax[1].imshow(phase_map, extent=[-4.25,4.25]*2, origin="lower", cmap="coolwarm", vmin=-1.2,vmax=1.2)
    for axis in ax:
        for h, (x,y) in enumerate(CENTRES): axis.text(x,y+.5,str(h+1),ha="center",color="#008d8d",fontweight="bold")
        axis.set(xlabel="Pupil x [m]",ylabel="Pupil y [m]")
    ax[0].set_title("Five equal-power holes · 0.7 m diameter")
    ax[1].set_title("Injected piston per hole")
    fig.colorbar(im,ax=ax[1],label="Piston [rad]")
    save(fig,"01_pupil","Synthetic NRM geometry and injected phase",
         "This is a synthetic five-hole mask, not surveyed VAMPIRES geometry. Each hole has unit sampled pupil power. The edge is softened by one pupil pixel; the phase is uniform within each hole.")

    fig, ax = plt.subplots(2,3,figsize=(13,8),layout="constrained")
    for k in range(3):
        field=np.asarray(fields[k]); amp=np.abs(field); mask=amp<amp.max()*1e-3
        ax[0,k].imshow(amp,extent=iextent,origin="lower",cmap="magma",norm=LogNorm(amp.max()*1e-3,amp.max()))
        im=ax[1,k].imshow(np.ma.masked_where(mask,np.angle(field)),extent=iextent,origin="lower",cmap="twilight",vmin=-np.pi,vmax=np.pi)
        ax[0,k].set_title(f"Hole {k+1} · propagated amplitude")
        ax[1,k].set_title(f"Hole {k+1} · phase ramp")
        for axis in ax[:,k]: axis.set(xlabel="Angle x [mas]",ylabel="Angle y [mas]")
    fig.colorbar(im,ax=list(ax[1]),label="Field phase [rad]")
    save(fig,"02_hole_fields","dLux propagation: individual coherent hole fields",
         "The first three hole fields are shown. Their amplitudes share the single-hole envelope; their location-dependent phase ramps produce the baseline splodges. These fields have no injected piston yet. Phase is hidden below 0.1% of peak amplitude.")

    fig, ax=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    max_i=max(float(image.max()),float(flat_image.max()))
    for axis,data,title in zip(ax[:2],[flat_image,image],["Zero pistons","Injected pistons"]):
        im=axis.imshow(data,extent=iextent,origin="lower",cmap="magma",norm=LogNorm(max_i*1e-5,max_i));axis.set(title=title,xlabel="Angle x [mas]",ylabel="Angle y [mas]")
    fig.colorbar(im,ax=list(ax[:2]),label="Sampled intensity [model units]")
    ax[2].plot(mas,np.asarray(flat_image)[n//2],label="Zero pistons")
    ax[2].plot(mas,np.asarray(image)[n//2],label="Injected pistons",alpha=.8)
    ax[2].set(xlim=(-200,200),xlabel="Angle x [mas]",ylabel="Intensity",title="Central-row fringe slice (y = +3 mas)");ax[2].legend()
    save(fig,"03_interferograms","Interferograms before and after piston injection",
         "Monochromatic 750 nm light, 6 mas pixels, 256 × 256 samples. The forward image is the squared magnitude of the coherent sum of all five dLux fields. Samples are pixel-centre values, not pixel-area integrals. Both images share the same intensity scale.")

    fig,ax=plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
    amp=np.abs(spectrum); lim=amp.max()
    im=ax[0].imshow(amp,extent=fextent,origin="lower",cmap="magma",norm=LogNorm(lim*1e-5,lim))
    fig.colorbar(im,ax=ax[0],label="Fourier amplitude")
    im=ax[1].imshow(np.ma.masked_where(amp<lim*1e-3,np.angle(spectrum)),extent=fextent,origin="lower",cmap="twilight",vmin=-np.pi,vmax=np.pi)
    fig.colorbar(im,ax=ax[1],label="Fourier phase [rad]")
    for axis in ax:
        axis.scatter(b[:,0],b[:,1],marker="+",color="cyan",s=40)
        axis.scatter(-b[:,0],-b[:,1],marker="x",color="white",s=20)
        for (x,y),label in zip(b,labels):axis.text(x+.12,y+.18,label,color="cyan",fontsize=8)
        axis.set(xlim=(-6.5,6.5),ylim=(-6.5,6.5),xlabel="λu [m]",ylabel="λv [m]")
    ax[0].set_title("Amplitude · expected centres overlaid")
    ax[1].set_title("Phase · low-amplitude pixels masked")
    save(fig,"04_fourier","Fourier plane: DC and the two orientations of every baseline",
         "Cyan crosses mark r_j − r_i; white crosses mark the conjugate peaks. The physical-centre FFT includes the even-grid half-pixel phase correction. Fourier axes are multiplied by wavelength to show baseline metres. Most peaks fall between Fourier pixels.")

    fig,ax=plt.subplots(2,5,figsize=(15,6.5),layout="constrained")
    for k,axis in enumerate(ax.flat):
        kernel=np.abs(kernels[k]);axis.imshow(kernel/kernel.max(),extent=fextent,origin="lower",cmap="magma",vmin=0,vmax=1)
        axis.scatter(*b[k],marker="+",color="cyan",s=65)
        axis.set(xlim=(b[k,0]-.95,b[k,0]+.95),ylim=(b[k,1]-.95,b[k,1]+.95),title=f"{labels[k]} · |b|={np.linalg.norm(b[k]):.2f} m",xlabel="λu [m]",ylabel="λv [m]")
    save(fig,"05_kernel_gallery","One matched Fourier kernel per hole pair",
         "K_ij = F[E_i E_j*]. Every panel is independently scaled to its peak to expose shape and subpixel placement. Extraction uses the full complex kernels with no threshold, rounding or peak-pixel selection. The plot limits only crop the display.")

    selected=0; k=kernels[selected]; predicted=expected[selected]*k
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    local=np.hypot(xx-b[selected,0],yy-b[selected,1])<.9
    for axis,data,title in zip(ax.flat,[np.abs(spectrum),np.abs(predicted),np.angle(spectrum),np.angle(predicted)],
                               ["Measured |D|","Expected |c K|","Measured phase","Expected phase(c K)"]):
        isphase="phase" in title
        plotted=np.ma.masked_where(np.abs(k)<np.abs(k).max()*1e-3,data) if isphase else data
        axis.imshow(plotted,extent=fextent,origin="lower",cmap="twilight" if isphase else "magma",vmin=-np.pi if isphase else 0,vmax=np.pi if isphase else np.abs(spectrum)[local].max())
        axis.set(xlim=(b[selected,0]-.9,b[selected,0]+.9),ylim=(b[selected,1]-.9,b[selected,1]+.9),title=title,xlabel="λu [m]",ylabel="λv [m]")
    save(fig,"06_single_splodge","Inspect baseline 1–2: measurement against its complex template",
         "The template is multiplied by the analytic coefficient exp[i(φ₁−φ₂)]. The measured spectrum also contains DC and all other baselines; any difference here includes their leakage. Phase panels share a −π to +π scale.")

    density=k.conj()*spectrum/np.sum(abs(k)**2)
    radius=np.hypot(xx-b[0,0],yy-b[0,1]); radii=np.linspace(0,2,100)
    cumulative=np.array([density[radius<=r].sum() for r in radii])
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    vmax=max(np.abs(density.real).max(),np.abs(density.imag).max())
    for axis,data,title in zip(ax[0],[density.real,density.imag],["Real contribution per Fourier pixel","Imaginary contribution per Fourier pixel"]):
        im=axis.imshow(data,extent=fextent,origin="lower",cmap="RdBu_r",vmin=-vmax,vmax=vmax)
        axis.set(xlim=(b[0,0]-.9,b[0,0]+.9),ylim=(b[0,1]-.9,b[0,1]+.9),title=title,xlabel="λu [m]",ylabel="λv [m]")
    fig.colorbar(im,ax=list(ax[0]),label="Contribution to extracted coefficient")
    ax[1,0].plot(radii,cumulative.real,label="Real");ax[1,0].plot(radii,cumulative.imag,label="Imaginary")
    ax[1,0].axhline(expected[0].real,color="C0",ls="--");ax[1,0].axhline(expected[0].imag,color="C1",ls="--")
    ax[1,0].legend();ax[1,0].set(xlabel="Integration radius in Fourier plane [m]",ylabel="Cumulative coefficient",title="Convergence across the splodge")
    ax[1,1].semilogy(radii,np.maximum(np.abs(cumulative-expected[0]),1e-16))
    ax[1,1].set(xlabel="Integration radius [m]",ylabel="|Partial coefficient − truth|",title="Error as Fourier pixels accumulate")
    save(fig,"07_projection","The matched-filter projection, pixel by pixel",
         "The integrand is K*D / Σ|K|². Summing it gives the complex fringe coefficient. Radial accumulation is a diagnostic only; the actual extractor uses the full grid. Dashed lines give the injected real and imaginary coefficients.")

    gram=np.asarray(extractor.normalised_gram()); response=np.asarray(extractor.response_matrix())
    offdiag=np.abs(response).copy();np.fill_diagonal(offdiag,np.nan)
    names=["DC"]+labels+[f"−{label}" for label in labels]
    fig,ax=plt.subplots(1,2,figsize=(15,7),layout="constrained")
    for axis,data,title in zip(ax,[np.maximum(np.abs(gram),1e-12),np.maximum(offdiag,1e-12)],
                               ["Normalised kernel Gram matrix","Projection response · diagonal hidden"]):
        im=axis.imshow(data,cmap="viridis",norm=LogNorm(1e-10,1))
        axis.set_xticks(range(len(names)),names,rotation=90,fontsize=7);axis.set_yticks(range(len(names)),names,fontsize=7)
        axis.set(title=title,xlabel="Input component",ylabel="Measured component")
        fig.colorbar(im,ax=axis,label="Absolute overlap / response")
    save(fig,"08_overlap","Does independent projection mix the baseline coefficients?",
         "All orientations and DC are included. The left matrix has unit-normalised kernels. The right matrix uses each extractor's own squared norm, so it measures coefficient leakage directly and need not be symmetric. Diagonal normalisation is not a deblending operation.")

    fig,ax=plt.subplots(2,2,figsize=(13,8),layout="constrained");x=np.arange(len(labels))
    phase_error=np.angle(coeff/expected)
    ax[0,0].plot(x,np.abs(expected),"o",ms=9,mfc="none",label="Truth");ax[0,0].plot(x,np.abs(coeff),"x",label="Extracted");ax[0,0].set(ylabel="|c|",title="Coefficient amplitude",ylim=(.999995,1.000005));ax[0,0].legend()
    ax[0,0].ticklabel_format(axis="y",style="plain",useOffset=False)
    ax[0,1].plot(x,np.angle(expected),"o",ms=9,mfc="none",label="Truth");ax[0,1].plot(x,np.angle(coeff),"x",label="Extracted");ax[0,1].set(ylabel="arg(c) [rad]",title="Coefficient phase");ax[0,1].legend()
    ax[1,0].bar(x,(abs(coeff)-1)*1e6);ax[1,0].set(ylabel="Amplitude error [ppm]",title="Amplitude residual")
    ax[1,1].bar(x,phase_error*1e6);ax[1,1].set(ylabel="Phase error [µrad]",title="Wrapped phase residual")
    for axis in ax.flat:axis.set_xticks(x,labels,rotation=45);axis.set_xlabel("Hole pair i–j")
    save(fig,"09_recovery","Recovered complex coefficients against the injected answer",
         "The analytic truth is c_ij = exp[i(φ_i−φ_j)]. Amplitude residuals are shown in parts per million and phase residuals in microradians. These are deterministic numerical/model residuals, not measurement uncertainties or demonstrated on-sky accuracy.")

    terms=np.asarray(fields)[pairs[:,0]]*np.asarray(fields)[pairs[:,1]].conj()
    dc_image=np.sum(abs(np.asarray(fields))**2,axis=0)
    reconstruction=dc_image+2*np.real(np.einsum("b,byx->yx",coeff,terms))
    residual=(reconstruction-np.asarray(image))/float(image.max())
    exact=dc_image+2*np.real(np.einsum("b,byx->yx",expected,terms))
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for axis,data,title in zip(ax[:2],[image,reconstruction],["Input interferogram","Rebuilt from extracted coefficients"]):
        axis.imshow(data,extent=iextent,origin="lower",cmap="magma",norm=LogNorm(max_i*1e-5,max_i));axis.set_title(title)
    bound=np.max(np.abs(residual))*1e6
    im=ax[2].imshow(residual*1e6,extent=iextent,origin="lower",cmap="RdBu_r",vmin=-bound,vmax=bound)
    ax[2].set_title("Reconstruction − input");fig.colorbar(im,ax=ax[2],label="Residual / input peak [ppm]")
    for axis in ax:axis.set(xlim=(-200,200),ylim=(-200,200),xlabel="Angle x [mas]",ylabel="Angle y [mas]")
    save(fig,"10_reconstruction","Do the extracted coefficients reproduce the fringes?",
         "The reconstructed image uses the extracted cross-term coefficients plus the known model auto-term envelope. It does not fit that envelope or infer photometry. Comparing the analytic coefficient reconstruction to the independently summed coherent fields checks the factor of two and conjugation conventions.")

    sweep=jnp.linspace(-1.2,1.2,31)
    piston_batch=jnp.broadcast_to(PISTONS,(len(sweep),5)).at[:,1].set(sweep)
    batch=jax.vmap(lambda p:model.image(p,fields))(piston_batch)
    sweep_c=np.asarray(extractor.extract(batch)["coefficients"][:,0])
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    ax[0].plot(sweep,-np.asarray(sweep),label="Analytic φ₁−φ₂",lw=3);ax[0].plot(sweep,np.angle(sweep_c),".",label="Extracted");ax[0].legend();ax[0].set(xlabel="Piston on hole 2 [rad]",ylabel="Baseline 1–2 phase [rad]",title="Sign and linear phase response")
    ax[1].plot(sweep,np.angle(sweep_c*np.exp(1j*np.asarray(sweep)))*1e6);ax[1].set(xlabel="Piston on hole 2 [rad]",ylabel="Phase residual [µrad]",title="Phase response residual")
    save(fig,"11_piston_sweep","A phase sweep, not just one successful extraction",
         "Hole 2 is swept over ±1.2 radians while other pistons stay fixed. Baseline 1–2 must respond with slope −1 under the declared Fourier convention. The extractor handles the stack as a batch.")

    fn=lambda p:jnp.angle(extractor.extract(model.image(p,fields))["coefficients"])
    jac=np.asarray(jax.jacfwd(fn)(PISTONS))
    analytic=np.zeros_like(jac);analytic[np.arange(len(pairs)),pairs[:,0]]=1;analytic[np.arange(len(pairs)),pairs[:,1]]=-1
    fig,ax=plt.subplots(1,3,figsize=(13,6),layout="constrained")
    for axis,data,title in zip(ax,[analytic,jac,(jac-analytic)*1e6],["Analytic incidence matrix","JAX autodiff through extraction","Autodiff − analytic [×10⁻⁶]"]):
        lim=1 if axis is not ax[2] else np.max(abs(jac-analytic))*1e6
        im=axis.imshow(data,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto");axis.set_xticks(range(5),range(1,6));axis.set_yticks(range(10),labels);axis.set(xlabel="Hole piston",ylabel="Baseline phase",title=title);fig.colorbar(im,ax=axis)
    save(fig,"12_gradients","Differentiation through the JAX extraction",
         "Expected ∂arg(c_ij)/∂φ_h = δ_ih − δ_jh, away from phase wraps. JAX differentiates the coherent image, physical-centre FFT and complex projection. Small residuals reflect the same finite-grid cross-talk seen above. This does not yet validate gradients of every optical parameter.")

    truth_all=np.concatenate([[1],expected,expected.conj()])
    predicted_leakage=(response@truth_all)[1:1+len(pairs)]
    stats={"max_complex_coefficient_error":float(np.max(abs(coeff-expected))),
           "max_amplitude_error_ppm":float(np.max(abs(abs(coeff)-1))*1e6),
           "max_phase_error_microradian":float(np.max(abs(phase_error))*1e6),
           "max_normalised_kernel_overlap":float(np.max(abs(gram-np.eye(len(gram))))),
           "max_offdiagonal_projection_response":float(np.nanmax(offdiag)),
           "max_leakage_prediction_error":float(np.max(abs(coeff-predicted_leakage))),
           "max_exact_reconstruction_error_over_peak":float(np.max(abs(exact-np.asarray(image)))/float(image.max())),
           "max_extracted_reconstruction_error_over_peak":float(np.max(abs(residual))),
           "max_piston_jacobian_error":float(np.max(abs(jac-analytic))),
           "measured_fourier_dc_real":float(np.real(result['fourier_dc'])),
           "captured_power_per_hole":np.sum(abs(np.asarray(fields))**2,axis=(-2,-1)).tolist(),
           "max_baseline_m":float(np.linalg.norm(b,axis=1).max()),
           "fourier_nyquist_baseline_m":wl/(2*delta),
           "centres_m":CENTRES.tolist(),"pistons_rad":np.asarray(PISTONS).tolist(),
           "wavelength_m":wl,"hole_diameter_m":float(model.hole_diameter),
           "pupil_pixels":192,"pupil_extent_m":8.5,"image_pixels":n,"pixel_scale_rad":delta,
           "versions":{v:importlib.metadata.version(v) for v in ['jax','jaxlib','dLux','zodiax','equinox','numpy','matplotlib']},
           "python":platform.python_version(),"jax_x64":bool(jax.config.jax_enable_x64)}
    (OUT/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    np.savez_compressed(OUT/'experiment.npz',centres=CENTRES,pistons=np.asarray(PISTONS),pairs=pairs,
                        baselines=b,pupils=np.asarray(pupils),fields=np.asarray(fields),image=np.asarray(image),
                        spectrum=spectrum,kernels=kernels,coefficients=coeff,expected=expected,
                        gram=gram,response=response,piston_jacobian=jac)
    summary=(f"Maximum amplitude error: {stats['max_amplitude_error_ppm']:.3f} ppm. "
             f"Maximum phase error: {stats['max_phase_error_microradian']:.3f} µrad. "
             f"Maximum normalised off-diagonal kernel overlap: {stats['max_normalised_kernel_overlap']:.3g}.")
    cards='\n'.join(f'<section id="{name}"><h2>{idx+1:02d} · {html.escape(title)}</h2><p>{html.escape(cap)}</p><a href="{name}.png"><img src="{name}.png" alt="{html.escape(title)}" loading="lazy"></a><p><a href="{name}.pdf">Vector PDF</a> · <a href="{name}.png">Full-size PNG</a></p></section>' for idx,(name,title,cap) in enumerate(gallery))
    doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NRM splodge extraction · first experiment</title><style>body{font:17px/1.6 system-ui,sans-serif;background:#fafaf7;color:#24363b;max-width:1180px;margin:45px auto;padding:0 24px}h1{font-size:42px;line-height:1.15}h2{font-size:25px}section{padding:28px 0;border-top:1px solid #d7dedc}img{width:100%;height:auto}a{color:#087f8c}.tag{letter-spacing:.14em;font-size:13px;text-transform:uppercase;color:#087f8c}.summary{background:#e8f1ef;padding:22px;border-radius:8px}code{font-size:15px}p{max-width:1000px}</style><header><p class="tag">NRM · JAX + dLux + zodiax · experiment 001</p><h1>From interferogram to complex fringe coefficients</h1><p>A monochromatic, noiseless five-hole experiment. Follow the pupil, coherent propagation, Fourier splodges, matched kernels and recovered answer.</p></header>'''
    doc+=f'<div class="summary"><strong>Measured numerical recovery</strong><p>{summary}</p><p>These are controlled synthetic results, not instrument performance. The remaining coefficient error is explained by the full kernel response matrix; no joint deblending is applied.</p></div>'
    doc+='<p><strong>Scope:</strong> synthetic mask; 750 nm; identical 0.7 m holes; 6 mas pixel-centre sampling; unit pupil power per hole; uniform Fourier weights; no image window. Outputs are raw fringe coefficients, not flux-normalised science visibilities. No noise, bandwidth, polarimetry or calibration is included.</p><p><strong>Convention:</strong> K<sub>ij</sub> = F[E<sub>i</sub>E<sub>j</sub>*], peak at (r<sub>j</sub> − r<sub>i</sub>)/λ; c<sub>ij</sub> = exp[i(φ<sub>i</sub> − φ<sub>j</sub>)]. The forward image is |Σ E<sub>i</sub> exp(iφ<sub>i</sub>)|².</p>'
    doc+=cards+'<section><h2>Reproduce and inspect</h2><p>Run <code>PYTHONPATH=src python examples/demo.py</code> from the project root using the recorded dependency versions.</p><p><a href="metrics.json">Parameters, versions and metrics</a> · <a href="experiment.npz">Numerical arrays (NPZ)</a></p><p>Reference: <a href="https://sail-labs.github.io/AMICAL/tutorial/">AMICAL Fourier-sampling documentation</a>. This prototype is independently implemented and has not been compared numerically with AMICAL.</p></section></html>'
    (OUT/'index.html').write_text(doc)
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':main()
