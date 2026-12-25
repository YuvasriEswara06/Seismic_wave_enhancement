import os
import numpy as np
import matplotlib.pyplot as plt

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
    """Unsmoothed seismic section display with robust percentile clipping."""
    vlim = float(np.percentile(np.abs(data), 99.0))
    n_samples, n_traces = data.shape
    tmax = n_samples / fs

    plt.figure(figsize=(7, 6))
    plt.imshow(
        data,
        cmap="seismic",
        aspect="auto",
        vmin=-vlim,
        vmax=vlim,
        extent=[0, n_traces, tmax, 0],
    )

    plt.title(title, fontsize=15)
    plt.xlabel("Trace", fontsize=12, fontweight="bold")
    plt.ylabel("Time (s)", fontsize=12, fontweight="bold")
    plt.colorbar(label="Amplitude")

    if save_relpath is not None:
        out = os.path.join(project_root(), save_relpath)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        plt.savefig(out, dpi=180, bbox_inches="tight")
        print(f"Saved figure: {out}")

    plt.show()

def compute_snr_local(signal, noisy_signal):
    """Local helper to verify SNR exactly."""
    noise = noisy_signal - signal
    signal_energy = np.sum(signal**2)
    noise_energy = np.sum(noise**2)
    return 10.0 * np.log10(signal_energy / noise_energy)

if __name__ == "__main__":
    print("Loading Case A data...")
    weak = load_npy("data/synthetic/weak.npy")
    noisy_gaussian = load_npy("data/synthetic/noisy.npy")

    max_amp = np.max(np.abs(weak))

    print("Generating raw Non-Gaussian Erratic Spikes...")
    np.random.seed(42) 
    
    spikes = np.zeros_like(weak)
    spike_mask = np.random.rand(*weak.shape) < 0.05
    random_signs = np.random.choice([1, -1], size=spike_mask.sum())
    
    # We use 3.0x here to create the raw shape, the scaler will handle the rest
    spikes[spike_mask] = random_signs * (max_amp * 3.0)

    # 1. Isolate the original Gaussian noise
    noise_gaussian = noisy_gaussian - weak
    
    # 2. Combine the raw noises
    raw_combined_noise = noise_gaussian + spikes

    # 3. Mathematically enforce EXACTLY -14.0 dB
    target_snr_db = -14.0
    
    energy_signal = np.sum(weak**2)
    energy_raw_noise = np.sum(raw_combined_noise**2)
    
    # E_noise = E_signal / (10^(SNR/10))
    target_noise_energy = energy_signal / (10.0**(target_snr_db / 10.0))
    
    # Calculate the exact scaling multiplier needed
    scale_factor = np.sqrt(target_noise_energy / energy_raw_noise)
    
    # 4. Scale the noise and add to clean signal
    final_noise = raw_combined_noise * scale_factor
    noisy_mixed = weak + final_noise

    # Verify the math
    final_snr = compute_snr_local(weak, noisy_mixed)
    print("-" * 40)
    print(f"Mathematical Target SNR: {target_snr_db:.4f} dB")
    print(f"Actual Generated SNR:    {final_snr:.4f} dB")
    print("-" * 40)

    # Save the new extreme Case B dataset
    save_npy("data/synthetic/noisy_mixed.npy", noisy_mixed)
    print("Successfully generated noisy_mixed.npy")
    
    print("Rendering graph immediately...")
    plot_section(
        noisy_mixed, 
        "Case B: Mixed Noise (-14 dB Exact)", 
        save_relpath="results/case_b_nongaussian/noisy_mixed_input.png"
    )