import numpy as np
import os
import matplotlib.pyplot as plt

from snr_metrics import compute_snr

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

def hankel_matrix(x, L):
    """
    Build Hankel trajectory matrix from 1D vector x (length M).
    H is L x K where K = M-L+1.
    """
    M = len(x)
    K = M - L + 1
    H = np.empty((L, K), dtype=x.dtype)
    for i in range(L):
        H[i, :] = x[i:i+K]
    return H

def hankel_diagonal_averaging(H):
    """
    Reconstruct 1D vector from Hankel matrix by anti-diagonal averaging.
    If H is L x K, output length is L+K-1.
    """
    L, K = H.shape
    M = L + K - 1
    y = np.zeros(M, dtype=H.dtype)
    c = np.zeros(M, dtype=np.float64)

    for i in range(L):
        for j in range(K):
            y[i + j] += H[i, j]
            c[i + j] += 1.0

    return y / c

def tsvd(H, rank_r):
    """
    Truncated SVD reconstruction of matrix H keeping top rank_r components.
    """
    U, s, Vh = np.linalg.svd(H, full_matrices=False)
    r = min(rank_r, len(s))
    return (U[:, :r] * s[:r]) @ Vh[:r, :]


def mssa_fx_denoise(data_tx, fs=500.0, L=50, rank_r=5, fmax=80.0):
    """
    f-x MSSA denoising:
    - FFT along time
    - For each frequency up to fmax: Hankel across channels -> TSVD -> diagonal avg
    - iFFT back to time


    data_tx shape: (N_time, N_chan)
    """
    N, M = data_tx.shape
    if L >= M:
        raise ValueError(f"L={L} must be < number of channels M={M}")


    # rFFT along time (complex)
    X = np.fft.rfft(data_tx, axis=0)  # shape (Nf, M)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    Nf = X.shape[0]


    # Only process up to fmax (since our signal is 10–35 Hz in paper)
    idx_max = np.searchsorted(freqs, fmax, side="right")
    idx_max = max(1, min(idx_max, Nf))


    # Y = X.copy()
    Y = np.zeros_like(X)


    for fi in range(1, idx_max):  # skip DC=0
        x_f = X[fi, :]  # complex vector length M across channels

        # Build Hankel
        H = hankel_matrix(x_f, L=L)

        # TSVD
        H_hat = tsvd(H, rank_r=rank_r)

        # Diagonal averaging to reconstruct channel vector
        y_f = hankel_diagonal_averaging(H_hat)

        # y_f length should be M
        if len(y_f) != M:
            # In case of numeric/shape issues, truncate/pad safely
            y_f = y_f[:M] if len(y_f) > M else np.pad(y_f, (0, M-len(y_f)))

        Y[fi, :] = y_f

    # Back to time domain
    denoised = np.fft.irfft(Y, n=N, axis=0).real
    return denoised

def plot_section(data, title, save_relpath=None):
    plt.figure(figsize=(8, 10))
    plt.imshow(data, aspect="auto", cmap="seismic")
    plt.title(title)
    plt.xlabel("Channel Number")
    plt.ylabel("Time Samples")
    plt.colorbar()
    if save_relpath is not None:
        out = os.path.join(project_root(), save_relpath)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        plt.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {out}")
    plt.show()


if __name__ == "__main__":
    noisy = load_npy("data/synthetic/noisy.npy")


    # MSSA parameters
    fs = 500.0
    L = 35        
    rank_r = 7    
    fmax = 60.0    


    print("Running f-x MSSA denoising...")
    mssa_denoised = mssa_fx_denoise(noisy, fs=fs, L=L, rank_r=rank_r, fmax=fmax)


    save_npy("data/synthetic/mssa_denoised.npy", mssa_denoised)


    plot_section(mssa_denoised, "Fig. 4(a) Denoised Data Using MSSA",
                 save_relpath="results/synthetic_results/fig4a_mssa.png")
   
    # ---> INDENT THESE LINES SO THEY ARE PART OF THE IF BLOCK <---
    weak = load_npy("data/synthetic/weak.npy")
   
    snr_noisy = compute_snr(weak, noisy)
    snr_mssa = compute_snr(weak, mssa_denoised)


    print("SNR noisy:", snr_noisy)
    print("SNR after MSSA:", snr_mssa)