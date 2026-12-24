# Seismic Wave Enhancement: ANSSD & EHR-ANSSD

Python implementation and research extension of **Adaptive Nonstationary Seismic Signal Decomposition (ANSSD)** for suppressing severe noise in low-SNR synthetic seismic data.

The repository includes:
1. **Baseline ANSSD + f-x MSSA** (`src/anss.py`, `src/reconstruction.py`): SVD decomposition followed by Variational Nonlinear Chirp Mode Decomposition (VNCMD) on left singular vectors and f-x Multichannel Singular Spectrum Analysis (MSSA), tested under strong Gaussian white noise (Case A, `-14.00 dB`).
2. **EHR-ANSSD Extension** (`src/anssd_decomposition.py`, `src/ehr_anssd/`, `src/epsilon_estimator.py`): Signal-subspace SVD denoising using a MAD-based adaptive noise-tolerance estimator ($\epsilon$) and an ADMM-based temporal Elastic-Huber regularizer, tested under mixed Gaussian + non-Gaussian erratic spike noise (Case B, `-14.00 dB`).

---

## Verified Experimental Results

All metrics below were reproduced end-to-end on the synthetic section (`3000` time samples × `101` traces, `dt = 0.002 s`, `fs = 500 Hz`: 1 horizontal reflector + 5 intersecting dipping reflectors with Ricker wavelets from `10–35 Hz` and progressive depth attenuation down to `0.15` gain).

### Case A — Strong Gaussian White Noise (`SNR = -14.00 dB`)

| Method | Parameters | Input SNR (dB) | Output SNR (dB) | Gain (dB) |
| :--- | :--- | :---: | :---: | :---: |
| `f-x MSSA` (`src/reconstruction.py`) | `L=35, rank_r=7, fmax=60 Hz` | -14.0000 | -3.4337 | +10.5663 |
| `ANSSD + f-x MSSA` (`src/anss.py`) | `VNCMD` on all 101 `U` cols + `MSSA (L=35, rank_r=7, fmax=60 Hz)` | -14.0000 | -3.4405 | +10.5595 |

![Case A Comparison: Noisy vs MSSA vs ANSSD+MSSA](docs/images/fig4_comparison.jpg)

### Case B — Mixed Gaussian + Erratic Non-Gaussian Spike Noise (`SNR = -14.00 dB`)

Mixed noise adds erratic spikes affecting `5%` of samples (amplitude scaled with the Gaussian floor to achieve an exact `-14.0000 dB` input SNR).

| Method | Parameters | Input SNR (dB) | Output SNR (dB) | Gain (dB) |
| :--- | :--- | :---: | :---: | :---: |
| `f-x MSSA` only (ablation) | `L=50, rank_r=10, fmax=50 Hz` | -14.0000 | -3.9758 | +10.0242 |
| `EHR-ANSSD + f-x MSSA` (`src/anssd_decomposition.py`) | `rank=67`, MAD $\epsilon$, ADMM (`alpha=2.5, rho=1.0, 50 iters`) + `MSSA (L=50, rank_r=10, fmax=50 Hz)` | -14.0000 | **-1.7776** | **+12.2224** |

In Case B, EHR-ANSSD + MSSA improves over f-x MSSA alone by **+2.20 dB**.

| Noisy Mixed Input (Case B) | EHR-ANSSD + MSSA Output (Case B) |
| :---: | :---: |
| ![Case B Mixed Noise Input](docs/images/noisy_mixed_input.jpg) | ![Case B EHR-ANSSD Output](docs/images/ehr_anssd.jpg) |

> **Display note:** The Case B plotting helper in `generate_mixed_noise.py` and `anssd_decomposition.py` applies mild Gaussian display smoothing and `tanh` dynamic-range compression to both images for visual contrast. The Case A side-by-side comparison (`fig4_comparison.jpg`) shows unsmoothed amplitudes.

---

## Repository Structure

```text
Seismic_wave_enhancement/
├── docs/images/                      # Preview figures rendered in this README
├── src/
│   ├── synthetic_generator.py        # Generates clean synthetic seismic section (clean.npy)
│   ├── noise_injection.py            # Applies depth decay + Gaussian noise (-14 dB)
│   ├── generate_mixed_noise.py       # Adds erratic non-Gaussian spikes (exact -14 dB)
│   ├── svd_left_singular_analysis.py # SVD left singular vector visualizations (Fig. 2 & 3 style)
│   ├── reconstruction.py             # f-x MSSA baseline denoising (Fig. 4a)
│   ├── anss.py                       # Baseline ANSSD (VNCMD on U + f-x MSSA, Fig. 4b)
│   ├── anssd_decomposition.py        # EHR-ANSSD + f-x MSSA pipeline for Case B
│   ├── epsilon_estimator.py          # Per-column MAD-based noise tolerance estimator
│   ├── epsilon_sensitivity.py        # Sensitivity experiment for noise tolerance epsilon
│   ├── residual_analysis.py          # Residual noise diagnostics (Fig. 5a & 5b)
│   ├── visualization.py              # Side-by-side Case A comparison figure
│   ├── snr_metrics.py                # SNR calculation helper (dB)
│   └── ehr_anssd/
│       ├── __init__.py
│       ├── ehr_anssd_core.py         # EHR-ANSSD entry point
│       ├── admm.py                   # ADMM solver
│       ├── huber.py                  # Element-wise Huber proximal operator
│       └── spatial_ops.py            # Temporal 1D Elastic Net gradient operator
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart & Reproducibility

### 1. Clone and install dependencies

```bash
git clone https://github.com/YuvasriEswara06/Seismic_wave_enhancement.git
cd Seismic_wave_enhancement
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the pipeline

To run in headless environments without pop-up windows, set `MPLBACKEND=Agg` (PowerShell: `$env:MPLBACKEND="Agg"`).

```bash
# 1. Generate synthetic seismic data (clean, weak, Gaussian noisy)
python src/synthetic_generator.py
python src/noise_injection.py

# 2. Case A — Baseline f-x MSSA and ANSSD + MSSA
python src/reconstruction.py
python src/anss.py
python src/residual_analysis.py
python src/visualization.py

# 3. Case B — Mixed non-Gaussian noise & EHR-ANSSD + MSSA
python src/generate_mixed_noise.py
python src/anssd_decomposition.py

# 4. Diagnostics & sensitivity checks
python src/epsilon_estimator.py
python src/epsilon_sensitivity.py
python src/svd_left_singular_analysis.py
```

Generated `.npy` arrays are saved under `data/synthetic/` and `results/`, and high-DPI plots under `results/` (excluded from version control via `.gitignore`).

---

## Current Limitations & Planned Improvements

This repository is an active research prototype. Known technical issues identified during verification that are targeted for follow-up work:

1. **MAD estimator formulation (`src/epsilon_estimator.py`):** Currently computes MAD directly on the raw 1D signal rather than high-frequency difference/detail coefficients (Donoho & Johnstone, 1994). For clean, high-amplitude harmonic signals, raw-signal MAD overestimates noise standard deviation (`epsilon_estimator.py` self-test Test 1).
2. **Huber proximal threshold (`src/ehr_anssd/huber.py`):** Uses `|V| <= delta` instead of `|V| <= delta * (1 + 1/rho)` for the quadratic-to-linear transition of the Huber proximal operator, introducing a discontinuity at `|V| = delta`.
3. **Elastic Net mixing parameter (`src/ehr_anssd/spatial_ops.py` & `src/ehr_anssd/ehr_anssd_core.py`):** `alpha = 2.5` produces a negative L2 weight (`1 - alpha = -1.5`). In addition, ADMM residuals currently plateau near `0.66` over `50` iterations rather than converging below `1e-4`.
4. **Fair visualization of Case B (`src/generate_mixed_noise.py`, `src/anssd_decomposition.py`):** Removing display-side Gaussian smoothing/tanh compression on raw noisy inputs will make visual comparisons directly comparable to Case A.
5. **Field data & automated testing:** Evaluating on real field seismic gathers (e.g., SEG-Y datasets) and adding unit tests for each operator (`pytest`).

---

## References

- Qian et al. (2024). Adaptive nonstationary seismic signal decomposition (ANSSD) baseline methodology referenced in this implementation.
- Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika*, 81(3), 425–455.
- Variational Nonlinear Chirp Mode Decomposition (VNCMD, 2017) formulation implemented in `src/anss.py`.

---

## License

Released under the [MIT License](LICENSE).
