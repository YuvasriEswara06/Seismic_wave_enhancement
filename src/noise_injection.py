import numpy as np
import matplotlib.pyplot as plt
import os
# ===============================
# Helpers
# ===============================
def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_clean():
    path = os.path.join(project_root(), "data", "synthetic", "clean.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"clean.npy not found at: {path}. Run synthetic_generator.py first.")
    return np.load(path)

def save_npy(name, arr):
    path = os.path.join(project_root(), "data", "synthetic", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)
    print(f"Saved: {path}")

def snr_db(clean, observed):
    noise = observed - clean
    ps = np.mean(clean**2)
    pn = np.mean(noise**2) + 1e-12
    return 10.0 * np.log10(ps / pn)

def plot_section(data, title):
    plt.figure(figsize=(8, 10))
    plt.imshow(data, aspect="auto", cmap="seismic")
    plt.title(title)
    plt.xlabel("Channel Number")
    plt.ylabel("Time Samples")
    plt.colorbar()
    plt.show()

# ===============================
# Step 1: Systematically reduce signal strength (nonstationary weak signal)
# Paper says: reduce signal strength progressively (deep part weaker)
# We implement a time-dependent decay envelope.
# ===============================
def make_weak_signal(clean, min_gain=0.15):
    """
    min_gain: deepest part gain, e.g., 0.15 means deep signals reduced to 15%
    """
    n_samples = clean.shape[0]
    # Gain decreases smoothly from 1.0 (top) to min_gain (bottom)
    gain = np.linspace(1.0, min_gain, n_samples).reshape(-1, 1)
    weak = clean * gain
    return weak, gain.squeeze()

# ===============================
# Step 2: Add Gaussian white noise to reach a target SNR
# Paper's example raw SNR ~ -14 dB (they mention -14.03 dB in results)
# We'll target -14 dB by scaling Gaussian noise.
# ===============================
def add_gaussian_noise_to_target_snr(signal, target_snr_db=-14.0, seed=42):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(signal.shape)

    # Scale white noise so that SNR(signal, signal+noise) = target_snr_db
    ps = np.mean(signal**2)
    # Want: target_snr_db = 10 log10(ps/pn)  => pn = ps / 10^(snr/10)
    desired_pn = ps / (10 ** (target_snr_db / 10.0))
    current_pn = np.mean(white**2)
    scale = np.sqrt(desired_pn / (current_pn + 1e-12))

    noise = scale * white
    noisy = signal + noise
    return noisy, noise, scale

if __name__ == "__main__":
    clean = load_clean()

    # 1) Weak signal simulation (nonstationary attenuation)
    weak, gain = make_weak_signal(clean, min_gain=0.15)
    save_npy("weak.npy", weak)

    # 2) Add Gaussian noise to hit low SNR (paper-like)
    target = -14.0
    noisy, noise_only, scale = add_gaussian_noise_to_target_snr(weak, target_snr_db=target, seed=1)
    save_npy("noisy.npy", noisy)
    save_npy("noise_only.npy", noise_only)

    # Metrics
    snr_val = snr_db(weak, noisy)
    print(f"Target SNR: {target:.2f} dB | Achieved SNR: {snr_val:.2f} dB | Noise scale: {scale:.4f}")

    # Plots similar to Fig.1: (a) clean, (b) noisy, (c) noise
    plot_section(clean, "Fig. 1(a) Clean Synthetic Data")
    plot_section(noisy, "Fig. 1(b) Weak + Gaussian Noise (Low SNR)")
    plot_section(noise_only, "Fig. 1(c) Gaussian Noise Only")