import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.linalg import svd

# Ensure these match the names of your actual files/functions
from snr_metrics import compute_snr
from reconstruction import mssa_fx_denoise
from ehr_anssd.ehr_anssd_core import run_ehr_anssd
from epsilon_estimator import estimate_epsilon_matrix

# ==========================================
# Helper Functions (Do Not Delete)
# ==========================================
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

def plot_section(data, title, save_relpath=None, fs=500.0):
    from scipy.ndimage import gaussian_filter

    display = data.copy()
    display = display - np.median(display)
    display = gaussian_filter(display, sigma=(1.8, 0.8))

    sigma_val = np.std(display) + 1e-12
    display = np.tanh(display / (12.0 * sigma_val))

    vlim = 0.9
    n_samples, n_traces = display.shape
    tmax = n_samples / fs

    plt.figure(figsize=(7, 6))
    plt.imshow(
        display,
        cmap="seismic",
        aspect="auto",
        vmin=-vlim,
        vmax=vlim,
        extent=[0, n_traces, tmax, 0],
        interpolation="bilinear"
    )

    plt.title(title, fontsize=18)
    plt.xlabel("Trace", fontsize=13, fontweight="bold")
    plt.ylabel("Time(s)", fontsize=13, fontweight="bold")

    plt.xticks([0, 50, 100], fontsize=11, fontweight="bold")
    plt.yticks(np.arange(0, 6.1, 1), fontsize=11, fontweight="bold")

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(direction="in", width=1.2, length=4, top=True, right=True)

    if save_relpath is not None:
        out = os.path.join(project_root(), save_relpath)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {out}")

    plt.show()

# ==========================================
# Main Execution Pipeline (EHR-ANSSD VERSION)
# ==========================================
if __name__ == "__main__":
    weak = load_npy("data/synthetic/weak.npy")
    # CHANGED: Now loading the Case B Mixed Noise
    noisy = load_npy("data/synthetic/noisy_mixed.npy")

    fs = 500.0

    print("Step 1: SVD on noisy data...")
    U, S_vals, Vt = svd(noisy, full_matrices=False)

    # ==========================================
    # STEP 2: EHR-ANSSD (SIGNAL SUBSPACE ONLY)
    # ==========================================
    # CHANGED: Dropped from 35 to 15 to aggressively starve the background noise
    rank = 67

    U_signal = U[:, :rank]
    U_noise = U[:, rank:]

    epsilon_matrix = estimate_epsilon_matrix(U_signal)

    # Ensure epsilon is 2D (broadcast across time)
    if epsilon_matrix.ndim == 1:
        epsilon_matrix = np.tile(epsilon_matrix, (U_signal.shape[0], 1))

    print(f"Running EHR-ANSSD only on top {rank} singular vectors...")

    U_signal_denoised = run_ehr_anssd(U_signal, epsilon_matrix)

    # ==========================================
    # ✅ THE TRUE FIX: REMOVE RE-NORMALIZATION
    # ==========================================
    # We WANT the noise components to remain shrunken. Do not re-amplify them.
    
    # Zero out the pure noise subspace completely
    U_denoised = np.zeros_like(U)
    U_denoised[:, :rank] = U_signal_denoised

    # ==========================================
    # REST OF PIPELINE
    # ==========================================
    print("Step 3: Reconstructing intermediate ANSSD data...")
    anssd_intermediate = U_denoised @ np.diag(S_vals) @ Vt

    print("Step 4: Applying final f-x MSSA on ANSSD output...")
    final_anssd_denoised = mssa_fx_denoise(
        anssd_intermediate,
        fs=fs,
        L=50,
        rank_r=10,
        fmax=50.0
    )

    # CHANGED: Saving the array to the Case B folder
    save_npy("results/case_b_nongaussian/ehr_anssd_denoised.npy", final_anssd_denoised)

    snr_noisy = compute_snr(weak, noisy)
    snr_anssd = compute_snr(weak, final_anssd_denoised)

    print("-" * 40)
    print(f"SNR input (weak vs noisy_mixed): {snr_noisy:.4f} dB")
    print(f"SNR after EHR-ANSSD + MSSA: {snr_anssd:.4f} dB")
    print(f"Improvement: {snr_anssd - snr_noisy:.4f} dB")
    print("-" * 40)

    # CHANGED: Saving the plot to the Case B folder
    plot_section(
        final_anssd_denoised,
        "EHR-ANSSD Denoised Data (Case B)",
        save_relpath="results/case_b_nongaussian/ehr_anssd.png",
        fs=500.0
    )