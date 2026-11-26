# Local simulator: a short guide

This is research software in development. Treat results as experiments to validate, not calibrated astronomical measurements.

## Install and launch

Follow the commands in the [README](../README.md). Installation downloads Python dependencies; it may take several minutes. Use a virtual environment so this does not change other research environments. A CPU is sufficient. Python 3.12+ is required; development testing uses macOS/Python 3.14.

Run `python run.py` from the checkout with that environment activated. The browser opens automatically. Nothing is uploaded: the Python server and calculations run on your computer. The public project website only contains instructions.

If port 8765 is occupied, close the old simulator or run `python run.py --port 8766`. If the browser reports a network error, check the terminal for an error and ensure the server is still running. Use one active simulator page at a time: the current backend keeps a single simulation job. Stop with Ctrl+C.

## A useful first experiment

1. Choose **Point** in the source configuration. Inspect the preset before running: source presets and instrumental settings are distinct.
2. Start with ideal optics and no added noise. Select an NRM aperture. Keep sampling modest initially; large arrays and many images increase memory and runtime.
3. Click **Run**. It performs propagation, image generation and extraction. Compilation happens on the Python side; the first run or a change in array shape may be slower.
4. Inspect the sixteen reads, then the **Calibration and analysis** section. Compare model predictions with measurements using the display checkboxes and legend.
5. Add one effect at a time: atmosphere, common wavefront error, camera differential error or a polarizing optic. Location relative to HWP/FLC matters. Triple differences do not cancel arbitrary polarization mixing.
6. Enable photon/read noise under **Simulation**, choose a photon budget, read noise and number of images, and rerun. Atmosphere evolution changes the simulated images as well as the noise.

## Reading the plots

- **Input truth / analytic VIRGIL:** source predictions with different numerical representations; finite image sampling can make them differ.
- **Instrument prediction:** the source propagated through the configured model without measurement noise.
- **Measured:** extracted observables from the generated detector images.
- **Fit:** the available fitted source model; agreement alone does not guarantee a unique or correct source.
- **Residuals and 1-sigma bars:** compare differences with the estimated uncertainty. Reduced chi-squared is a diagonal diagnostic, not a covariance-aware goodness-of-fit test.

Unpolarized point sources should have differential visibility ratios near one and differential closure phases near zero in the ideal system. Zero noise-free residuals do not demonstrate uncertainty calibration. Extended polarized sources provide more demanding tests, and low-amplitude visibility ratios can be unstable.

Calibration controls are experimental. In particular, uniform Mueller correction cannot generally remove spatially varying polarization effects coupled to changing wavefronts. See [limitations](../README.md#scientific-limitations) before interpreting a failed or successful recovery.
