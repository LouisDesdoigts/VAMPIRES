# VAMPIRES polarimetric interferometry laboratory

**Research software in active development.** This is an experimental local simulator, not the official VAMPIRES instrument reduction pipeline or a validated science product. Interfaces, numerical methods and results may change.

Explore non-redundant-mask interferometry, polarized VIRGIL source models, dLux/JAX optical propagation, instrumental effects, photon/read noise, differential extraction and experimental calibration in a browser interface.

**[Public project page and quick guide](https://louisdesdoigts.github.io/VAMPIRES/)** · [Installation and use](docs/local-guide.md) · [Reduction methods](docs/interferometric-reduction.md)

## Run on your own computer

Requires Git and Python **3.12 or newer** with a supported JAX CPU installation. No account, paid hosting or GPU is required. The tested development environment is macOS with Python 3.14; other platforms need verification.

```sh
git clone https://github.com/LouisDesdoigts/VAMPIRES.git
cd VAMPIRES
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python run.py
```

On Windows use `py -3 -m venv .venv`, then `.venv\Scripts\Activate.ps1` in PowerShell instead of the creation/activation commands above.

The launcher opens **http://127.0.0.1:8765/**. Python performs the calculations locally; the browser displays the interface. Keep the terminal open and press Ctrl+C to stop. Subsequent launches only need environment activation and `python run.py`. Initial installation needs internet access; simulation does not use a hosted compute service. First JAX compilation can take longer than later runs.

For another port or to open the browser yourself:

```sh
python run.py --port 8766 --no-browser
```

## What to try

Start with the point-source preset and ideal optics. Run the full pipeline using **Run**, then inspect the calibration and analysis tab. Try Gaussian or disk presets, add one instrumental effect at a time, and compare measured quantities to the model predictions. Enable simulation noise and increase the number of images to explore uncertainty estimates. See the [short guide](docs/local-guide.md) for interpretation.

## Scientific limitations

- Calibration is a simulator-based research implementation, **not the complete on-sky VAMPIRES calibration procedure**. Baseline-dependent correction is experimental. Uniform Mueller correction can worsen results with evolving atmosphere or spatially varying polarization aberrations.
- Error bars are conditional on the assumed model/calibration. Calibration exposures are noiseless; calibration uncertainty is not propagated. Diagonal reduced chi-squared ignores correlations between baselines and closure triangles.
- Finite detector field, sampling, low visibility amplitudes and nonlinear ratios can bias extraction. Ensemble power/bispectrum noise debiasing is incomplete.
- Sources have Stokes V = 0; V is not reconstructed. Source fitting has limitations and is not proof of unique reconstruction or statistical coverage.
- The server is a single-user local application, not a production multi-user service. It binds to localhost.

## Development

```sh
python -m unittest discover -s tests -v
node tests/test_frontend_masks.cjs
```

Some fitting tests are slow. Tests check particular numerical cases; they do not establish general scientific validity. Historical experiment scripts under `examples/` may require regenerating their output datasets. Large generated reports, personal settings reports, screenshots and installed dependency copies are not distributed.

The dependency configuration pins the dLux and zodiax development commits used by this application and VIRGIL 0.4.1. Mask coordinates and provenance are in `outputs/geometry_review/geometries.json`; consult its review flags and source notes before scientific use. Reference AMICAL excerpts retain their upstream license and provenance in `reference/amical_1_8_1/`.

Please report reproducible bugs with the source/optics settings, array sizes, software versions and expected result. This repository currently has no project-wide license grant; included third-party material retains its own terms.
