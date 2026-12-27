# Seismic Wave Enhancement: ANSSD & EHR-ANSSD

Python implementation and research extension of **Adaptive Nonstationary Seismic Signal Decomposition (ANSSD)** for suppressing severe noise in low-SNR synthetic seismic data.

The repository includes:
1. **Baseline ANSSD + f-x MSSA** (`src/anss.py`, `src/reconstruction.py`): SVD followed by Variational Nonlinear Chirp Mode Decomposition (VNCMD) on left singular vectors and f-x Multichannel Singular Spectrum Analysis (MSSA).
2. **EHR-ANSSD Extension** (`src/anssd_decomposition.py`, `src/ehr_anssd/`, `src/epsilon_estimator.py`): Signal-subspace SVD denoising using a normalized second-order difference MAD noise-tolerance estimator ($\epsilon$) and an **exact, convergent variable-splitting ADMM solver** minimizing the convex Elastic-Huber objective:

$$\min_{S} \; H_\delta(U - S) + \alpha \|D_t S\|_1 + \beta \|D_t S\|_2^2$$

where $H_\delta$ is the Huber data-fidelity penalty (robust to non-Gaussian spikes) and $D_t$ is the temporal finite-difference operator combining L1 edge preservation with L2 waveform smoothness.

---

## Verified Experimental Results

Synthetic test section: `3000` time samples × `101` traces (`dt = 0.002 s`, `fs = 500 Hz`), containing 1 horizontal reflector and 5 intersecting dipping reflectors using Ricker wavelets (`10–35 Hz`) with progressive depth attenuation down to `0.15` gain.

### Comparison vs. Base Reference Paper [1]

| Noise Scenario | Method | Input SNR (dB) | Output SNR (dB) | Gain (dB) |
| :--- | :--- | :---: | :---: | :---: |
| **Gaussian only** | Base Paper [1] — MSSA *(Qian et al., 2024)* | -14.03 | -4.38 | +9.65 |
| **Gaussian only** | Base Paper [1] — ANSSD *(Qian et al., 2024)* | -14.03 | +0.29 | +14.32 |
| **Gaussian only** | `f-x MSSA` only (`L=50, r=6, fmax=50 Hz`) | -14.0000 | -2.3818 | +11.6182 |
| **Gaussian only** | **EHR-ANSSD + `f-x MSSA`** *(this implementation)* | -14.0000 | **+0.5143** | **+14.5143** |
| **Mixed (+ erratic spikes)** | `f-x MSSA` only (`L=50, r=6, fmax=50 Hz`) | -14.0000 | -2.3662 | +11.6338 |
| **Mixed (+ erratic spikes)** | **EHR-ANSSD + `f-x MSSA`** *(this implementation)* | -14.0000 | **+0.5215** | **+14.5215** |

**Key takeaway:** Using a single shared parameter set, **EHR-ANSSD + `f-x MSSA`** surpasses the base reference paper [1] (`+0.29 dB`, `+14.32 dB` gain) on both Gaussian noise (**`+0.5143 dB`**, `+14.5143 dB` gain) and mixed Gaussian + erratic spike noise (**`+0.5215 dB`**, `+14.5215 dB` gain), and improves over `f-x MSSA` alone by **+2.90 dB** (Case A) and **+2.89 dB** (Case B).

All `EHR-ANSSD` runs use the same hyperparameters across both Case A and Case B (no per-case tuning): `rank=20`, `delta_scale=1.5`, `alpha=0.001`, `beta=2.0`, `rho1=1.0`, `rho2=1.0`, `tol=1e-4`, followed by `f-x MSSA (L=50, rank_r=6, fmax=50 Hz)`.

- **ADMM convergence:** `21` iterations on Case A (`r_data = 9.87e-5`, `r_diff = 8.98e-5`); `19` iterations on Case B (`r_data = 6.83e-5`, `r_diff = 9.22e-5`).
- **Gain vs. `f-x MSSA` only:** `+2.8961 dB` (Case A) and `+2.8877 dB` (Case B).
- **Noise-floor estimation check:** On a 10 Hz sine wave with true Gaussian noise $\sigma = 0.0500$, `estimate_epsilon` recovers `0.0508` (error `0.0008`). On `epsilon_sensitivity.py` (chirp + true $\sigma = 0.5000$), it recovers `0.5019`.

### Visual Results (Unsmoothed Amplitudes)

All figures below show **raw, unsmoothed** seismic amplitudes with no display-side Gaussian blur or `tanh` compression.

**Case A — Strong Gaussian White Noise (`-14.00 dB`)**

![Case A: Noisy vs f-x MSSA vs EHR-ANSSD](docs/images/case_a_ehr_anssd_comparison.jpg)

**Case B — Mixed Gaussian + Erratic Non-Gaussian Spikes (`-14.00 dB`, 5% spike density)**

![Case B: Noisy vs f-x MSSA vs EHR-ANSSD](docs/images/case_b_ehr_anssd_comparison.jpg)

**Adaptive MAD Noise Tolerance Estimation (`src/epsilon_sensitivity.py`)**

![Epsilon sensitivity curve with MAD-estimated sigma](docs/images/epsilon_sensitivity.jpg)

> **Observation:** EHR-ANSSD strongly suppresses background random and erratic noise (lifting SNR by `+14.5 dB`), with modest amplitude attenuation visible on the highest-frequency shallow reflector (`35 Hz` at `t = 1.0 s`) due to temporal L2 smoothing.

---

## Key Mathematical Fixes Applied

- **`src/ehr_anssd/huber.py`:** Fixed the Huber proximal boundary condition from `|V| <= delta` to the exact continuous threshold `|V| <= delta * (1 + 1/rho)`.
- **`src/ehr_anssd/spatial_ops.py`:** Enforced non-negative convex Elastic Net weights (`alpha >= 0`, `beta >= 0`) and added `temporal_diff_matrix` and `soft_threshold`.
- **`src/ehr_anssd/admm.py`:** Replaced gradient-step approximation with exact variable-splitting ADMM (`S + Z = E`, `D_t S = P`) using a pre-factorized sparse LU solve (`splu`), achieving convergence below `1e-4` in ~20 iterations.
- **`src/epsilon_estimator.py`:** Switched MAD estimation from raw signal samples to normalized second-order finite differences (`diff(x, n=2) / sqrt(6)`), removing low-frequency wavelet energy so MAD measures only the noise floor.

---

## Repository Structure

```text
Seismic_wave_enhancement/
├── docs/images/                      # Preview figures rendered in this README
├── src/
│   ├── synthetic_generator.py        # Generates clean synthetic section (clean.npy)
│   ├── noise_injection.py            # Applies depth decay + Gaussian noise (-14 dB)
│   ├── generate_mixed_noise.py       # Adds erratic non-Gaussian spikes (exact -14 dB)
│   ├── svd_left_singular_analysis.py # SVD left singular vector analysis
│   ├── reconstruction.py             # f-x MSSA baseline denoising
│   ├── anss.py                       # Baseline ANSSD (VNCMD on U + f-x MSSA)
│   ├── anssd_decomposition.py        # EHR-ANSSD + f-x MSSA for Case A & Case B
│   ├── epsilon_estimator.py          # Adaptive 2nd-diff MAD noise estimator
│   ├── epsilon_sensitivity.py        # Sensitivity experiment for noise tolerance epsilon
│   ├── residual_analysis.py          # Residual noise diagnostics
│   ├── visualization.py              # Case A baseline comparison plot
│   ├── snr_metrics.py                # SNR calculation helper (dB)
│   └── ehr_anssd/
│       ├── __init__.py
│       ├── ehr_anssd_core.py         # EHR-ANSSD entry point
│       ├── admm.py                   # Exact variable-splitting ADMM solver
│       ├── huber.py                  # Exact element-wise Huber proximal operator
│       └── spatial_ops.py            # Difference matrix, soft-thresholding, Elastic Net grad
├── tests/
│   └── test_operators.py             # Unit tests (MAD, Huber prox, convexity, ADMM, SNR)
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

### 2. Run tests

```bash
python -m unittest discover -s tests -v
```

### 3. Run the pipeline

To run headlessly without pop-up windows, set `MPLBACKEND=Agg` (PowerShell: `$env:MPLBACKEND="Agg"`).

```bash
# Generate synthetic datasets (Case A Gaussian + Case B Mixed)
python src/synthetic_generator.py
python src/noise_injection.py
python src/generate_mixed_noise.py

# Run EHR-ANSSD + f-x MSSA on both Case A and Case B
python src/anssd_decomposition.py

# Optional: run baselines & diagnostics
python src/reconstruction.py
python src/anss.py
python src/epsilon_estimator.py
python src/epsilon_sensitivity.py
```

---

## Planned Extensions

- **Frequency-adaptive temporal regularization** to better preserve high-frequency (`35 Hz`) shallow reflections without sacrificing low-SNR background suppression.
- **2D spatial-temporal coupling** across adjacent traces (`D_x`) in addition to temporal coupling (`D_t`).
- **Field seismic evaluation** on public SEG-Y prestack/poststack gathers.

---

## References

1. Q. Qian, T. Hu, and T. Zeng, "Weak Seismic Signal Enhancement for Low Signal-to-Noise Ratio Data Using Adaptive Nonstationary Signal Decomposition," *IEEE Geosci. Remote Sens. Lett.*, vol. 21, pp. 1–5, 2024, Art. no. 3001305. doi: [10.1109/LGRS.2024.3371024](https://doi.org/10.1109/LGRS.2024.3371024).
2. D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet shrinkage," *Biometrika*, vol. 81, no. 3, pp. 425–455, 1994.
3. S. Chen, X. Dong, Z. Peng, W. Zhang, and G. Meng, "Nonlinear chirp mode decomposition: A variational method," *IEEE Trans. Signal Process.*, vol. 65, no. 22, pp. 6024–6037, Nov. 2017.

---

## License

Released under the [MIT License](LICENSE).

---

## Project Origin & Evolution

- **Phase 1 (Mar–Apr 2026 — Signal Processing Course):** Implemented the baseline ANSSD + `f-x MSSA` pipeline and initial EHR-ANSSD prototype (archived privately in `ANSSD_Project`).
- **Phase 2 (Dec 2026 — Refactoring & Mathematical Audit):** Corrected the Huber proximal boundary condition, replaced the gradient-step approximation with an exact variable-splitting ADMM solver (`splu`), switched MAD estimation to normalized 2nd-order differences, removed display-side smoothing, added mixed-noise benchmarking, and wrote unit tests.
