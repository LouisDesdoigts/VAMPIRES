# AMICAL source snapshot

AMICAL 1.8.1, Git commit `3cc75f51060192929d002defad53e0157445c7fd`.
Retrieved 2026-10-28 from https://github.com/SAIL-Labs/AMICAL .
`ami_function.py` and `bispect.py` are unmodified source files from
`src/amical/mf_pipeline/` at that commit. The upstream MIT license is included.
These files are reference material, not imported by the extraction package.

`get_infos_obs.py` was subsequently added from `src/amical/get_infos_obs.py`
at the same commit to supply reference mask centres for the injection-design
gallery. The gallery executes only its `get_mask` function. Hole sizes and
shapes in that gallery are illustrative, not taken from this coordinate table.

The diagnostic `examples/crosscheck_amical.py` executes only the AST function
definitions for `_peak_fft_method`, `_normalize_gain` and `_construct_ft_arr`.
It supplies NumPy and the upstream-equivalent `norm_max(a) = a / np.max(a)`.
It does not install AMICAL or execute its full pipeline.

The injection-recovery adapter additionally executes the unmodified function
definitions for `make_mf` and dependencies, mask indexing, peak mapping,
`_construct_ft_arr`, `_flatten_fringe_peaks` and `_compute_complex_bs`.
`idl_function.py` is copied from the same pinned commit's
`src/amical/mf_pipeline/idl_function.py` to supply `dist` and `array_coords`.
The adapter supplies reviewed geometry/wavelength/pixel-scale lookups, simple
attribute containers, NumPy `norm_max` and a no-op progress iterator. AMICAL's
FFT peak construction, overlap correction and complex/bispectrum extraction
are unchanged. This excludes `extract_bs` FITS handling, noise debiasing,
covariance estimation and the public calibration workflow. Both native and
half-pixel-origin-aligned results are retained. See
`examples/amical_recovery_adapter.py` for the complete scope.
