"""
anssd_decomposition.py
======================
Runs the EHR-ANSSD + f-x MSSA denoising pipeline for BOTH:
  - Case A: Strong Gaussian white noise (data/synthetic/noisy.npy, -14 dB)
  - Case B: Mixed Gaussian + erratic spike noise (data/synthetic/noisy_mixed.npy, -14 dB)

Uses a single shared set of parameters across both cases, and saves fair,
unsmoothed side-by-side comparison figures:
  [Noisy Input]  |  [f-x MSSA Only]  |  [EHR-ANSSD + f-x MSSA]

Usage:
    python src/anssd_decomposition.py           # runs Case A and Case B
    python src/anssd_decomposition.py gaussian  # runs Case A only
    python src/anssd_decomposition.py mixed     # runs Case B only
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd

from snr_metrics import compute_snr
from reconstruction import mssa_fx_denoise
from ehr_anssd.ehr_anssd_core import run_ehr_anssd
from epsilon_estimator import estimate_epsilon_matrix


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_npy(rel_path):
    path = os.path.join(project_root(), rel_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path)


def save_npy(rel_path, arr):
    path = os.path.join(project_root(), rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)
    print(f"Saved: {path}")


def plot_comparison(noisy, mssa, ehr, title_prefix, save_relpath, fs=500.0, percentile=99.0):
    """
    Fair, unsmoothed side-by-side seismic section comparison.
    No display-side Gaussian smoothing or tanh compression is applied so the
    true noise floor and recovered events are shown honestly.
    """
    n_samples, n_traces = noisy.shape
    tmax = n_samples / fs
    extent = [0, n_traces, tmax, 0]

    vlim_noisy = float(np.percentile(np.abs(noisy), percentile))
    vlim_denoised = float(np.percentile(np.abs(np.concatenate([mssa.ravel(), ehr.ravel()])), 99.5))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)

    axes[0].imshow(noisy, aspect="auto", cmap="seismic", vmin=-vlim_noisy, vmax=vlim_noisy, extent=extent)
    axes[0].set_title(f"{title_prefix}\nNoisy Input (-14.00 dB)", fontsize=12)
    axes[0].set_xlabel("Trace", fontsize=11)
    axes[0].set_ylabel("Time (s)", fontsize=11)

    axes[1].imshow(mssa, aspect="auto", cmap="seismic", vmin=-vlim_denoised, vmax=vlim_denoised, extent=extent)
    axes[1].set_title("f-x MSSA Only", fontsize=12)
    axes[1].set_xlabel("Trace", fontsize=11)
    axes[1].set_yticks([])

    im2 = axes[2].imshow(ehr, aspect="auto", cmap="seismic", vmin=-vlim_denoised, vmax=vlim_denoised, extent=extent)
    axes[2].set_title("EHR-ANSSD + f-x MSSA", fontsize=12)
    axes[2].set_xlabel("Trace", fontsize=11)
    axes[2].set_yticks([])

    cbar = fig.colorbar(im2, ax=axes, shrink=0.85, aspect=30)
    cbar.set_label("Amplitude (denoised scale)", fontsize=11)

    out = os.path.join(project_root(), save_relpath)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved figure: {out}")
    plt.close(fig)


def run_case(
    case_name,
    noisy_relpath,
    out_dir,
    fs=500.0,
    rank=20,
    delta_scale=1.5,
    alpha=0.001,
    beta=2.0,
    mssa_L=50,
    mssa_rank=6,
    mssa_fmax=50.0,
):
    print("\n" + "=" * 60)
    print(f"  {case_name}")
    print("=" * 60)

    weak = load_npy("data/synthetic/weak.npy")
    noisy = load_npy(noisy_relpath)

    # Baseline ablation: f-x MSSA only with the exact same MSSA parameters
    mssa_only = mssa_fx_denoise(noisy, fs=fs, L=mssa_L, rank_r=mssa_rank, fmax=mssa_fmax)

    # Step 1: SVD on noisy section
    print("Step 1: SVD on noisy data...")
    U, S_vals, Vt = svd(noisy, full_matrices=False)

    # Step 2: Adaptive per-column MAD noise estimation & EHR-ANSSD (signal subspace)
    U_signal = U[:, :rank]
    epsilon_vec = estimate_epsilon_matrix(U_signal)
    print(
        f"Step 2: Estimated epsilon range on top {rank} U columns: "
        f"[{epsilon_vec.min():.5f}, {epsilon_vec.max():.5f}]"
    )

    U_signal_denoised = run_ehr_anssd(
        U_signal,
        epsilon_vec[np.newaxis, :],
        delta_scale=delta_scale,
        alpha=alpha,
        beta=beta,
        max_iter=150,
        tol=1e-4,
        verbose=True,
    )

    U_denoised = np.zeros_like(U)
    U_denoised[:, :rank] = U_signal_denoised

    # Step 3: Reconstruct intermediate data
    print("Step 3: Reconstructing intermediate EHR-ANSSD data...")
    intermediate = U_denoised @ np.diag(S_vals) @ Vt

    # Step 4: Final f-x MSSA spatial filtering
    print("Step 4: Applying final f-x MSSA...")
    ehr_denoised = mssa_fx_denoise(intermediate, fs=fs, L=mssa_L, rank_r=mssa_rank, fmax=mssa_fmax)

    save_npy(f"{out_dir}/ehr_anssd_denoised.npy", ehr_denoised)

    snr_in = compute_snr(weak, noisy)
    snr_mssa = compute_snr(weak, mssa_only)
    snr_ehr = compute_snr(weak, ehr_denoised)

    print("-" * 60)
    print(f"Input SNR            : {snr_in:+.4f} dB")
    print(f"f-x MSSA only SNR    : {snr_mssa:+.4f} dB  (Gain: {snr_mssa - snr_in:+.4f} dB)")
    print(f"EHR-ANSSD + MSSA SNR : {snr_ehr:+.4f} dB  (Gain: {snr_ehr - snr_in:+.4f} dB)")
    print(f"Improvement vs MSSA  : {snr_ehr - snr_mssa:+.4f} dB")
    print("-" * 60)

    plot_comparison(
        noisy,
        mssa_only,
        ehr_denoised,
        case_name,
        f"{out_dir}/ehr_anssd_comparison.png",
        fs=fs,
    )

    return snr_in, snr_mssa, snr_ehr


if __name__ == "__main__":
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

    if mode in ("all", "gaussian", "case_a"):
        run_case(
            case_name="Case A: Gaussian Noise",
            noisy_relpath="data/synthetic/noisy.npy",
            out_dir="results/case_a_gaussian",
        )

    if mode in ("all", "mixed", "case_b"):
        run_case(
            case_name="Case B: Mixed Gaussian + Erratic Spikes",
            noisy_relpath="data/synthetic/noisy_mixed.npy",
            out_dir="results/case_b_nongaussian",
        )
