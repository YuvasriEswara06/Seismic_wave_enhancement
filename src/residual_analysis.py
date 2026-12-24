import numpy as np
import matplotlib.pyplot as plt
import os

def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_npy(path):
    return np.load(os.path.join(project_root(), path))

def plot_section(data, title, save_path):
    plt.figure(figsize=(8,10))
    plt.imshow(data, aspect='auto', cmap='seismic')
    plt.title(title)
    plt.xlabel("Channel Number")
    plt.ylabel("Time Samples")
    plt.colorbar()

    full_path = os.path.join(project_root(), save_path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    plt.savefig(full_path, dpi=200, bbox_inches='tight')

    print("Saved:", full_path)
    plt.show()


if __name__ == "__main__":

    noisy = load_npy("data/synthetic/noisy.npy")
    mssa = load_npy("data/synthetic/mssa_denoised.npy")
    anssd = load_npy("data/synthetic/anssd_denoised.npy")

    residual_mssa = noisy - mssa
    residual_anssd = noisy - anssd

    plot_section(
        residual_mssa,
        "Fig. 5(a) Residual Noise After MSSA",
        "results/synthetic_results/fig5a_residual_mssa.png"
    )

    plot_section(
        residual_anssd,
        "Fig. 5(b) Residual Noise After ANSSD",
        "results/synthetic_results/fig5b_residual_anssd.png"
    )