# ==========================
# src/visualization.py
# ONLY: Figure 4 comparison (Noisy vs MSSA vs ANSSD+MSSA) in ONE saved image
# ==========================

import numpy as np
import matplotlib.pyplot as plt
import os

def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_npy(rel_path: str) -> np.ndarray:
    path = os.path.join(project_root(), rel_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return np.load(path)

def robust_vlim(arrays, percentile=99.5) -> float:
    """
    Robust symmetric color limit based on percentile of absolute values.
    Using 99.5 prevents the visual "gain" from being turned up on the 
    background static, keeping the white areas beautifully clean.
    """
    vals = np.concatenate([np.abs(a).ravel() for a in arrays])
    return float(np.percentile(vals, percentile))

def save_fig4_comparison(
    noisy_path="data/synthetic/noisy.npy",
    mssa_path="data/synthetic/mssa_denoised.npy",
    anssd_path="data/synthetic/anssd_denoised.npy",
    out_path="results/synthetic_results/fig4_comparison.png",
    percentile=99.5 
):
    """
    Creates and saves ONE publication-ready image:
    [Noisy] [MSSA] [ANSSD+MSSA]
    """
    print("Loading datasets for comparison...")
    noisy = load_npy(noisy_path)
    mssa = load_npy(mssa_path)
    anssd = load_npy(anssd_path)

    # Calculate limits separately so the noisy data doesn't hijack the scale!
    vlim_noisy = robust_vlim([noisy], percentile=percentile)
    
    # Calculate a SHARED limit just for the denoised datasets for a fair comparison
    vlim_clean = robust_vlim([mssa, anssd], percentile=percentile)

    # Calculate physical extent (Trace 0-101, Time 0-6s)
    fs = 500.0
    n_samples, n_traces = noisy.shape
    tmax = n_samples / fs
    ext = [0, n_traces, tmax, 0]

    # Create the figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    # 1. Noisy Data
    im0 = axes[0].imshow(noisy, aspect="auto", cmap="seismic", vmin=-vlim_noisy, vmax=vlim_noisy, extent=ext)
    axes[0].set_title("Input Noisy Data (SNR ≈ -14 dB)", fontsize=14, pad=10)
    axes[0].set_xlabel("Trace", fontsize=12)
    axes[0].set_ylabel("Time (s)", fontsize=12)

    # 2. MSSA Denoised
    im1 = axes[1].imshow(mssa, aspect="auto", cmap="seismic", vmin=-vlim_clean, vmax=vlim_clean, extent=ext)
    axes[1].set_title("Fig. 4(a) MSSA Denoised", fontsize=14, pad=10)
    axes[1].set_xlabel("Trace", fontsize=12)
    axes[1].set_yticks([])  # Hide Y-axis ticks for a cleaner look

    # 3. ANSSD + MSSA Denoised
    im2 = axes[2].imshow(anssd, aspect="auto", cmap="seismic", vmin=-vlim_clean, vmax=vlim_clean, extent=ext)
    axes[2].set_title("Fig. 4(b) ANSSD+MSSA Denoised", fontsize=14, pad=10)
    axes[2].set_xlabel("Trace", fontsize=12)
    axes[2].set_yticks([])  # Hide Y-axis ticks for a cleaner look

    # Add a single shared colorbar for the denoised scale
    cbar = fig.colorbar(im2, ax=axes, shrink=0.85, aspect=30)
    cbar.set_label("Amplitude (MSSA/ANSSD scale)", fontsize=12)

    # Save the figure
    out_full = os.path.join(project_root(), out_path)
    os.makedirs(os.path.dirname(out_full), exist_ok=True)
    plt.savefig(out_full, dpi=300, bbox_inches="tight")
    print(f"Saved Fig.4 comparison image: {out_full}")

    plt.show()

if __name__ == "__main__":
    save_fig4_comparison()