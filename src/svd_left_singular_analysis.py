import numpy as np
import matplotlib.pyplot as plt
import os

def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_npy(name):
    path = os.path.join(project_root(), "data", "synthetic", name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return np.load(path)

def compute_svd_left(data):
    # data shape: (time_samples, channels)
    # full_matrices=True gives U as (N x N) which matches paper discussion (3000x3000)
    U, S, Vt = np.linalg.svd(data, full_matrices=True)
    return U, S, Vt

def plot_left_matrix(U, title, cols=101):
    # show only first 101 columns (paper does this)
    Usub = U[:, :cols]
    plt.figure(figsize=(8, 6))
    plt.imshow(Usub, aspect='auto', cmap='seismic')
    plt.title(title)
    plt.xlabel("Left singular vector index (first 101 columns)")
    plt.ylabel("Time samples")
    plt.colorbar()
    plt.show()

def plot_column_compare(U_clean, U_noisy, col_idx, title):
    # col_idx is 1-based in paper (NO.2 means index=2). We'll convert.
    j = col_idx - 1
    plt.figure(figsize=(10, 4))
    plt.plot(U_clean[:, j], 'k', linewidth=1.2, label=f"Clean U[:,{col_idx}] (black)")
    plt.plot(U_noisy[:, j], 'r', linewidth=1.0, label=f"Noisy U[:,{col_idx}] (red)")
    plt.title(title)
    plt.xlabel("Time samples")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


if __name__ == "__main__":
    clean = load_npy("clean.npy")
    noisy = load_npy("noisy.npy")

    print("Computing SVD for CLEAN data...")
    Uc, Sc, Vtc = compute_svd_left(clean)

    print("Computing SVD for NOISY data...")
    Un, Sn, Vtn = compute_svd_left(noisy)

    # Fig. 2 style: show left singular vector matrices (first 101 columns)
    plot_left_matrix(Uc, "Fig. 2(a) Left Singular Vector Matrix (Clean) - First 101 Columns", cols=101)
    plot_left_matrix(Un, "Fig. 2(b) Left Singular Vector Matrix (Noisy) - First 101 Columns", cols=101)

    # Fig. 3 style: compare column #2 and #5
    plot_column_compare(Uc, Un, col_idx=2, title="Fig. 3(a) Column #2 of Left Singular Vector (Clean vs Noisy)")
    plot_column_compare(Uc, Un, col_idx=5, title="Fig. 3(b) Column #5 of Left Singular Vector (Clean vs Noisy)")