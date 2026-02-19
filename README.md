# Multi-Band Light Curve Fitting Pipeline

A Python pipeline for fitting multi-band light curves of variable stars using multiband Lomb-Scargle periodogram analysis. The code combines photometric time-series data from multiple astronomical surveys — **Gaia DR3**, **OGLE**, **VMC**, and **WISE** — and performs simultaneous multi-band Fourier fitting to extract periods, amplitudes, phases, and mean magnitudes.

---

## Overview

`lcurves_code_V2.0.2.py` processes a catalogue of variable stars and, for each source:

1. **Loads** photometric time-series data from up to four surveys (Gaia G/BP/RP, OGLE I/V, VMC J/K/Y, WISE W1/W2/W3/W4).
2. **Optionally averages** data points taken within a short time window (configurable `delta_t`) using inverse-variance weighted means.
3. **Computes** a multiband Lomb-Scargle periodogram (`astropy.timeseries.LombScargleMultiband`) to find the dominant period.
4. **Derives** Fourier model parameters (zero-point magnitude, amplitude, phase) for each photometric band.
5. **Saves** the fitted parameters, data-quality metrics (chi-squared, clumpiness, burstiness), and per-band number of data points to a CSV file.
6. **Generates** diagnostic light curve plots with observed data and fitted models overlaid.

---

## Requirements

- Python 3.8+
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [Astropy](https://www.astropy.org/) (for `LombScargle`, `LombScargleMultiband`, `Time`)
- [SciPy](https://scipy.org/) (for peak detection in the periodogram)
- [Matplotlib](https://matplotlib.org/)
- [tqdm](https://tqdm.github.io/) (progress bar)

Install all dependencies with:

```bash
pip install numpy pandas astropy scipy matplotlib tqdm
```

---

## Directory Structure

The code expects the following data layout relative to the `lightcurves_github/code/` directory:

```
lightcurves/
├── GAIA/
│   └── Cgold_epoch_phot/          # Gaia DR3 epoch photometry CSV files
│       └── EPOCH_PHOTOMETRY-Gaia DR3 <source_id>.csv
├── OGLE/
│   └── ogle_lightcurves/
│       ├── I/                     # OGLE I-band .dat files
│       └── V/                     # OGLE V-band .dat files
├── VMC/
│   └── timeseries_all/            # VMC time-series CSV files (<source_id>_{J,K,Y}.csv)
├── WISE/
│   └── wise_lcurves/              # WISE IPAC tables (<source_id>_{allwise,neowise}.ipac)
└── lightcurves_github/
    ├── catalogue/
    │   └── GGSCS_catalogue_light_2massJD.csv   # Input source catalogue
    ├── code/
    │   └── lcurves_code_V2.0.2.py              # Main script
    ├── results_csv/                             # Output CSV with fitted parameters
    ├── figures/                                 # Output light curve plots
    └── logfile/                                 # Processing log files
```

---

## Classes

### `TimeSeries`

Represents a single-band photometric time series (time, magnitude, error). Provides:

- **`periodogram()`** — Computes the Lomb-Scargle periodogram and determines the best-fit period.
- **`plot()`** — Plots the time series with error bars and optional model overlay.
- **`plot_periodogram()`** — Displays the periodogram with the identified best period.

### `GaiaSource`

Reads and cleans Gaia DR3 epoch photometry for G, BP, and RP bands. Applies quality filters (rejected photometry, variability flags) and converts fluxes to magnitude errors.

### `OgleSource`

Reads OGLE I-band and V-band light curve `.dat` files. Converts HJD to full Julian Date.

### `VmcSource`

Reads VMC J, K, and Y band time-series CSV files. Converts MJD to Julian Date.

### `WiseSource`

Reads AllWISE and NEOWISE IPAC tables for W1–W4 bands, merging data from both surveys into unified per-band time series.

### `AverageMagnitude`

Groups data points within a configurable time window (`delta_t`) and computes inverse-variance weighted mean magnitudes. Useful for averaging out intra-night scatter or closely spaced observations.

### `Multiband`

The core fitting class. Combines multiple `TimeSeries` objects across bands and performs:

- **`run_lsm()`** — Runs the multiband Lomb-Scargle analysis and identifies the dominant period.
- **`derive_lsm_model()`** — Computes the LSM model predictions for each band.
- **`calculate_lightcurve_model_parameters_from_thetas()`** — Extracts physical Fourier parameters (zero-point magnitude $A_0$, amplitude $A_n$, phase $\phi_n$) from the fitted theta vectors.
- **`build_lightcurve_model_from_parameters()`** — Reconstructs the model light curve from Fourier parameters.
- **`plot()`** — Produces a combined plot showing observed data, fitted model, and median magnitudes for all bands.
- **`compare_models()`** — Overlays the direct LSM model and the parameter-reconstructed model for validation.

---

## Configuration

The main execution block at the bottom of the script exposes the following parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `nbands` | `1` | Number of Fourier harmonic terms per band |
| `nbase` | `1` | Number of Fourier harmonic terms for the base model |
| `time_avg` | `10.0` | Time window (days) for averaging nearby data points |
| `nstars` | `None` | Number of stars to process (`None` = all) |
| `save_csv_path` | `../results_csv/lightcurve_parameters_Gaia_VMC_WISE_test.csv` | Output CSV path |
| `log_path` | `../logfile/lightcurve_Gaia_VMC_WISE_test.txt` | Log file path |
| `enable_logging` | `True` | If `True`, log to file; if `False`, print to console |
| `min_period` | `60.0` | Minimum period to search (days) |
| `max_period` | `None` | Maximum period to search (`None` = full baseline) |

---

## Usage

1. Place the photometric data files in the expected directory structure (see above).
2. Ensure the catalogue CSV (`GGSCS_catalogue_light_2massJD.csv`) is in the `catalogue/` directory.
3. Adjust configuration parameters in the script as needed.
4. Run the script:

```bash
cd lightcurves_github/code/
python lcurves_code_V2.0.2.py
```

### Output

- **CSV file** (`results_csv/`) containing, for each star:
  - `GAIA_ID`, `Period`
  - Per-band: `MagZero`, `Amplitude`, `Phase`, `Thetas`
  - `npoints_tot` and per-band `npoints`
  - `chi_squared` (goodness of fit)
  - Per-band `clumpiness` and `burstiness` (temporal sampling quality metrics)
- **Plots** (`figures/`) — One PNG per star showing observed data with model overlay.
- **Log file** (`logfile/`) — Processing progress and diagnostics.

---

## Quality Metrics

The pipeline computes the following data-quality indicators for each source:

- **Chi-squared** — Sum of squared residuals between observed magnitudes and the model, evaluated at observed epochs.
- **Clumpiness** — Ratio of the standard deviation to the mean of the inter-observation time gaps. High values indicate irregular temporal sampling.
- **Burstiness** — Normalized measure $B = (\sigma_\Delta - \mu_\Delta) / (\sigma_\Delta + \mu_\Delta)$ where $\Delta$ are the time gaps. Ranges from $-1$ (periodic) to $+1$ (bursty).

---

## Notes

- The script filters the input catalogue to retain only sources that have available light curve files across all required surveys (Gaia + VMC + WISE in the current configuration).
- OGLE data loading is present in the code but commented out in the main loop; it can be re-enabled by uncommenting the relevant lines.
- Results are appended to the output CSV if it already exists, allowing for incremental processing.