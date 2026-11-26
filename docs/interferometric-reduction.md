# Interferometric reduction: first implementation

Research and implementation: 2026-11-13.

## Reuse decision

Use AMICAL's image-to-fringe extraction core, with an independent exact-frequency
DFT backend for numerical controls. Keep the reduction product separate from
both the simulator and the eventual inference library.

The workspace already contains a pinned, MIT-licensed AMICAL 1.8.1 source snapshot
(commit `3cc75f51060192929d002defad53e0157445c7fd`) and a narrow extraction adapter.
The new example reuses it, including fringe-peak weights, overlap correction and
complex extraction. It does **not** import AMICAL's plotting/FITS stack or claim
parity with its public noise-debiased `extract_bs` pipeline.
[AMICAL source](https://github.com/SAIL-Labs/AMICAL/tree/3cc75f51060192929d002defad53e0157445c7fd)

[VIRGIL](https://github.com/benjaminpope/virgil) is principally the downstream
JAX modelling/fitting/imaging layer. Its main-branch `docs/conventions.md`,
`docs/data_io.md`, `observables.py` and closure implementation were inspected.
It uses negative-exponential visibilities, baseline vectors in metres,
wavelengths in metres, and closure phases in radians internally. Its sky-image
orientation differs from our detector-array convention; a future adapter must
explicitly rotate/reflect detector coordinates into East/North.

The branch search found `gravity-reader-exposure-match`, `apep-gravity`,
`move-gravity-review` and `claude/vlti-noise-design-7e57f9`. READMEs were checked;
the first branch's OIFITS reader was inspected in detail: it matches closure
rows to visibility rows by station identities and exposure time, including
GRAVITY's differing table timestamps. Branch names alone do not establish a
working raw-image pipeline. No branch code has been transplanted.
[Exposure-matching reader](https://github.com/benjaminpope/virgil/blob/gravity-reader-exposure-match/src/virgil/oifits.py)

The instrument reduction work is in
[virgil-vlti](https://github.com/benjaminpope/virgil-vlti). Its documented GRAVITY
calibration starts with ESO pipeline uncalibrated `*_VIS` products, not raw
camera images. It estimates calibrator transfer functions, calibrates V² and
triple products, and handles diameter/systematic uncertainties. Its README
reports validation against ESO products; we have not independently repeated
that validation. PIONIER currently has error-model support; MATISSE is at
inspection/header support. This is useful architecture for our later
calibrator stage, not a replacement for AMICAL's fringe extraction.

## Implemented interface

`src/nrm_splodge/reduction.py` provides:

- `MaskGeometry`: station pairs, baseline vectors and all closure triangles.
- `reduce_images`: arbitrary leading image axes, using direct DFT extraction.
- `calibrate_coefficients`: shared normalization/calibration after any linear
  fringe extractor, including the pinned AMICAL adapter.
- `observables`: complex V, V², complex bispectrum, closure phase and flags.

For pair `(a,b)`, the baseline is `r_b-r_a`. For triangle `(a,b,c)`,
`B = V_ab V_bc conj(V_ac)` and `CP = arg(B)` in radians. Each extraction uses
`exp(-2πi (u*x+v*y))`. The direct backend uses pixel origin `(n-1)/2`.
The AMICAL adapter conjugates upstream baseline orientation and corrects its
half-pixel origin. It currently explicitly requires even square images because
upstream otherwise crops odd images. Direct DFT accepts odd/even images.

Calibration is `V = (C/F) / (C_point/F_point)`. Reference and science must share
sampling, mask and extractor. The default F is measured image sum. Known
incident flux is an explicit alternative for simulator validation; it cannot
be assumed known for real data. Finite-field losses can bias image-sum
normalization differently for a point and an extended source.

Zero/invalid flux or negligible reference response is flagged rather than
silently floored into a visibility. Zero science amplitude remains valid V²=0
but its phase is flagged. No leading axes are averaged: the simulator's
`(Q/U, HWP, FLC, camera, y, x)` becomes `(Q/U, HWP, FLC, camera, baseline)`.
These 16 different modulation measurements are not independent repeats from
which to estimate noise.

## Running and validation

From the workspace, in the existing vampires Python environment:

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_reduction.py
PYTHONPATH=src python examples/reduce_interferometry.py
```

The example reduces all 27 saved VAMPIRES seven-hole point/binary injections
with both methods and writes `outputs/interferometric_reduction/observables.npz`
and `summary.json`. It checks AMICAL output against the existing benchmark to
absolute tolerance 2e-12. On this fixture, RMS complex errors against analytical
truth are approximately 1.11e-4 (direct) and 3.24e-3 (AMICAL). This is a numerical
comparison on one noiseless fixture, not general superiority or a noise test.

Four reduction tests cover independent analytical pixel-binary truth on odd
and even grids, preservation of 16 state axes, station-piston closure
cancellation, complex transfer/flux calibration, and invalid-data flags.

## Next layers

1. Connect this reducer to live simulator frames for the actual sparse masks,
   using a matching point-source response. A filled aperture is redundant;
   arbitrary hole-triangle closure extraction should not be applied to it.
2. Add repeated exposures and detector noise; implement and independently test
   AMICAL noise-bias corrections and covariance before assigning uncertainties.
   All closure triangles are correlated; do not fit them as independent errors.
3. Add observable-level calibrator transfer functions: V² division and circular
   closure-phase subtraction. Coherent complex-reference division above is a
   controlled simulation diagnostic, not a way to recover atmospheric phases.
4. Add Fourier polarimetry with complex coherent fluxes and I-based
   normalization. Do not normalize signed Q/U by their own nearly-zero DC;
   forming V² first discards information needed for linear Stokes demodulation.
5. Export verified sky-oriented OIFITS/OIData with realistic uncertainties and
   metadata, then use VIRGIL for model fits or imaging.

The live simulator now calls `examples/live_interferometry.py` and displays UV
coverage, amplitude/V², and closure phase below the image groups. Select total
recovered I or any of the 16 camera reads. The live path uses direct DFT (odd
and even detectors), not the even-only AMICAL adapter. Each image uses measured
captured-flux normalization and the matching ideal dLux point PSF. Truth is the
intrinsic source evaluated at the same frequencies, with the source's integer
pixel origin explicitly accounted for. Per-read truth uses the nominal ideal
analyser projection, excluding optical errors. Filled apertures show a mask
selection prompt instead of assigning meaningless discrete hole closures.
Two live integration tests cover all read projections, changing aberrations,
even source origins, and filled-aperture handling.

## Differential live view

The bottom-of-page default is now Q/U triple-differential visibility, with
single/double tiers and individual visibilities available as diagnostics.
`differential_observables` consumes the 16 DC-normalized camera Fourier arrays;
it never transforms a demodulated image and does not require the point PSF.

For amplitude A, R_hf=A_hf1/A_hf2; D_h=sqrt(R_hA/R_hB);
T=sqrt(D_0/D_1). CPs use camera differences and half-differences across each
modulator. This implements the normalization in Norris et al. (2015), §3,
equations 1–5: https://arxiv.org/pdf/1405.7426 . The original instrument used
an LCVR; the simulator uses the corresponding FLC swap states. Truth is reduced
from ideal analyser projections of input I,Q,U through the same estimator.

Limitations: one noiseless exposure per state, no temporal power/bispectrum
averaging or detector bias subtraction, finite-field normalization, and phase-branch assumptions (the sign-aligned circular means require
consistent instrumental phase offsets; antipodal means are flagged).
Differential amplitude ratios are not pixel-space fractional Stokes images;
scalar channel throughput is removed by per-channel DC normalization.


## Plot and closure audit

Visibility panels now use azimuth modulo 180 degrees with baseline length as
colour, matching the display described in Norris et al. Fig. 4/7. Q and U,
UV coverage, both differential CP panels, and residuals remain visible together.
CP is plotted against the longest triangle baseline, a diagnostic convention
rather than a unique parametrization of triangle geometry.

The previous wrap-before-half-difference selected the wrong branch for ideal
120-degree differential CP (returning -60 degrees). Sign-aligning the swapped
states and taking their circular mean fixes this; ±120 and ±179 degree cases
are tested. A circular mean near zero resultant is flagged. This does not
resolve arbitrary large instrumental offsets without calibration information.
An independent pixel binary DFT is also checked against analytical complex
visibilities and their triple product.

`outputs/interferometric_reduction/closure-audit.json` records ideal dLux
three-hole runs: the ring has CP zero to numerical precision, while the
asymmetric dust model has truth Q=-36.214°, U=25.717°. Increasing the detector
from 97 to 193 pixels at fixed pitch reduces CP RMS error from 0.0515° to
0.0233°. Residual finite-field/extraction error remains; this is not a claim
of validated real-data accuracy or of convergence for every aperture.

## VIRGIL source benchmarks and model fitting

The source selector now offers point, Gaussian, unequal Gaussian binary, and
polarized Gaussian binary benchmarks, using `virgil-astro==0.4.1`. Legacy
ring/dust models remain explicitly labelled legacy. VIRGIL GaussianDisk supplies
component renders and independent continuous visibility predictions. The point
benchmark uses an exact centred delta for propagation (the native PointSource
render is deliberately smoothed for visualization) and PointSource.model for
continuous predictions. Binary components have fixed sigma=0.15 lambda/D.
The simulator adds constant companion Q/U polarization; VIRGIL does not supply
that polarimetric wrapper. The source offset is expressed in detector axes,
with explicit reversal of VIRGIL's East-left/North-up rendering convention.

The fit button runs six fixed multistarts for binaries, independently of the
injected position, and renders the best-fit I/Q/U. It fits per-read squared
visibilities and independent station-0 closure phasors, using VIRGIL renders,
the ideal dLux PSF, and matching finite detector crops. Equal numerical weights
are used: this is not a statistically calibrated likelihood. Absolute
ideal-point-reference visibilities are needed to identify unpolarized geometry;
this is not a claim that differential-only data recover an unpolarized source.
Gaussian sigma is fitted; binary x/y, flux fraction, and (for polarized binary)
polarization degree are fitted. Component size and polarization angle are fixed.
Fitted images are parametric reconstructions, with no uncertainty estimate.
Instrument aberrations are not included in the fitting model, so non-ideal
optics may bias the result. No injected parameters initialize the fit.

Grey diamonds distinguish native continuous VIRGIL visibility predictions from
the sampled-source truth circles. White crosses show the finite-field best-fit
predictions. Differences between continuous and sampled source predictions are
sampling diagnostics, not calibrated instrumental residuals.

Measured calibrated |V| below the configurable threshold (default 0.02) flags
ratios and associated closures. Truth does not control this flag. Ratios are
plotted as log10(R), so the null is zero and the axis never implies negative
amplitude ratios. True source visibility nulls can still produce arbitrarily
large ratios when the threshold is disabled.

### VIRGIL-only MAP workflow (2026-11-13)

The live source selector and backend now support only VIRGIL point, Gaussian,
binary and polarized-binary benchmarks. Old browser configurations migrate to a
Gaussian; explicit legacy source requests to the backend are rejected. Binary
polarization is assigned by our Stokes wrapper around VIRGIL Gaussian components.

`Fit VIRGIL MAP` fits the per-read point-calibrated V² and station-0 triangle
closure phases. The objective is half the sum of squared V² residuals divided
by sigma_V²² plus kappa times (1 - cos(delta closure phase)), where kappa is the
inverse square of the assumed phase scale in radians. This is a Gaussian V²
likelihood and von Mises phase likelihood. Bounded uniform parameter priors make
this MAP estimate equivalent to bounded maximum likelihood. The bounds and
assumed error scales are shown with the result. They are not uncertainties
estimated from this noiseless simulation. Correlations between reads/observables
are not modelled, so this is not yet a real-data uncertainty analysis.

The fit starts independently of injected geometry; the input source is used only
for post-fit validation/residual images. Binary component width and polarization
angle are fixed, as labelled. It assumes the ideal PSF, includes detector-field
cropping and source sampling, and does not infer atmospheric or instrumental
aberrations. It produces a parametric source image, not a free-pixel image.

Displays include input and MAP I/Q/U, signed MAP-minus-input source residuals
with separate residual scales, and measured-minus-MAP Q/U ratios and wrapped
closure-phase residuals. Automated tests cover ideal recovery on odd/even grids,
all four source families, analytic Gaussian visibility, Stokes physicality,
invalid-source/error-scale rejection, and visible mismatch under aberrations.


### Resolved polarized benchmarks

The UI now emphasizes differential observables; ordinary V² and CP still enter the MAP likelihood but their plots are removed. Resolved examples use VIRGIL GaussianDisk components: an unpolarized core plus a uniformly polarized Gaussian halo, a tangentially polarized ring, or a lopsided ring (arc). The ring/arc are explicit mixtures of 24 overlapping Gaussians with width 0.22 times radius, not native VIRGIL ring classes. Arc component weights follow 1 + 0.65 cos(azimuth − orientation). Local Stokes weights are physical; polarization is assigned by this simulator. MAP fits radius/halo sigma, extended flux fraction and polarization with fixed orientation, width ratio and arc asymmetry.

Tests recover all three extended source families through ideal dLux propagation and the finite-field MAP model. A static NCPA ring test checks that beam swapping reduces image error by at least a factor of five and removes false polarization of the unpolarized control. This does not remove NCPA-induced PSF blur.

Image diagnostics offer signed asinh/linear stretch, display gain and central crop zoom. These only affect presentation. Common scales are retained within groups; peak values and numerical-zero labels make blank residuals explicit.

### Independent component configuration

The live UI uses `virgil_components`: a central star (point or Gaussian), optional disk/halo, and optional point/Gaussian companion. Each component has independent linear polarization degree and angle. Disk and companion fluxes are ratios to the star and are normalized jointly, so both can be enabled together. Ring/arc angles are offsets from the local tangential pattern; halo polarization is uniform. Existing examples migrate to this configuration with point stars and point companions by default.

VIRGIL PointSource supplies exact analytic visibility. Its Gaussian image display kernel is bypassed: the central point is a single delta pixel; off-grid companions use positive bilinear deposition on the source grid. The latter has sampling error relative to the analytic point and converges as sampling improves. Gaussian components use VIRGIL rendering. Simulation and finite-detector MAP use the same sampled source representation. MAP fits enabled Gaussian sizes, disk size/flux/polarization and companion position/flux/polarization; stellar polarization and angles remain fixed configuration inputs, not independently inferred polarization measurements.
