import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.linalg import svd

# Import helper functions
from snr_metrics import compute_snr
from reconstruction import mssa_fx_denoise  # Imports the MSSA function for Step 4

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

def plot_section(data, title, save_relpath=None):
    # VISUAL FIX: Clip the extreme top amplitudes to clean up the visual background
    clip_val = np.percentile(np.abs(data), 95) 
    
    plt.figure(figsize=(8, 10))
    # Apply vmin and vmax to force low-amplitude noise into the "white" background
    plt.imshow(data, aspect="auto", cmap="seismic", vmin=-clip_val, vmax=clip_val)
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

# ==========================================
# VNCMD Mathematical Engine (2017 Paper)
# ==========================================
def create_smoothing_operator(N):
    e = np.ones(N)
    D = diags([e, -2*e, e], [0, 1, 2], shape=(N-2, N), format='csr')
    Omega = D.T @ D
    return Omega

def apply_vncmd_1d(signal, fs, initial_IFs, alpha=0.2, mu=0.01, max_iter=30, tol=1e-6):
    N = len(signal)
    K = len(initial_IFs)
    Omega = create_smoothing_operator(N)
    
    I = eye(N, format='csr')
    Solver_Matrix_uv = I + (1.0 / alpha) * Omega
    Solver_Matrix_f  = I + (1.0 / mu) * Omega
    
    u = np.zeros((K, N))
    v = np.zeros((K, N))
    f = np.tile(np.array(initial_IFs)[:, np.newaxis], (1, N))
    lambda_lagrange = np.zeros(N)
    
    for iteration in range(max_iter):
        u_old, v_old, f_old = np.copy(u), np.copy(v), np.copy(f)
        
        phases = 2 * np.pi * np.cumsum(f, axis=1) / fs
        cos_phases = np.cos(phases)
        sin_phases = np.sin(phases)
        
        modes = u * cos_phases - v * sin_phases
        
        for k in range(K):
            sum_other_modes = np.sum(np.delete(modes, k, axis=0), axis=0)
            residual_k = signal - sum_other_modes + (lambda_lagrange / alpha)
            
            demod_c = residual_k * cos_phases[k, :]
            demod_s = residual_k * (-sin_phases[k, :])
            
            u[k, :] = spsolve(Solver_Matrix_uv, demod_c)
            v[k, :] = spsolve(Solver_Matrix_uv, demod_s)
            
            phi_k = np.unwrap(np.arctan2(v[k, :], u[k, :]))
            delta_f = np.gradient(phi_k) * fs / (2 * np.pi)
            
            f[k, :] = spsolve(Solver_Matrix_f, f_old[k, :] + delta_f)
            f[k, :] = np.clip(f[k, :], 0.1, fs/2)
            
            modes[k, :] = u[k, :] * np.cos(phases[k, :]) - v[k, :] * np.sin(phases[k, :])

        sum_all_modes = np.sum(modes, axis=0)
        lambda_lagrange += alpha * (signal - sum_all_modes)
        
        diff_u = np.linalg.norm(u - u_old) / (np.linalg.norm(u_old) + 1e-10)
        diff_v = np.linalg.norm(v - v_old) / (np.linalg.norm(v_old) + 1e-10)
        
        if diff_u < tol and diff_v < tol:
            break

    return modes, sum_all_modes

# ==========================================
# Main Execution Pipeline (2024 Paper)
# ==========================================
if __name__ == "__main__":
    weak = load_npy("data/synthetic/weak.npy")
    noisy = load_npy("data/synthetic/noisy.npy")
    
    fs = 500.0
    initial_freqs = [10, 15, 20, 25, 30, 35]
    
    print("Step 1: SVD on noisy data...")
    U, S, Vt = svd(noisy, full_matrices=False)
    
    U_denoised = np.zeros_like(U)
    num_vectors = U.shape[1]
    
    print(f"Step 2: VNCMD on ALL {num_vectors} singular vectors...")
    
    for j in range(num_vectors):
        # Print progress so you know it's working
        if j == 0 or (j + 1) % 10 == 0:
            print(f"  Cleaning U column {j+1}/{num_vectors} with VNCMD...")
            
        signal_1d = U[:, j]
        
        # Apply the VNCMD algorithm with tuned parameters
        _, cleaned_signal_1d = apply_vncmd_1d(
            signal=signal_1d, 
            fs=fs, 
            initial_IFs=initial_freqs,
            alpha=0.2,   
            mu=0.01,     
            max_iter=30  
        )
        
        # MATHEMATICAL FIX: SVD Norm Constraint
        # This prevents the algorithm from artificially amplifying pure noise vectors
        norm_val = np.linalg.norm(cleaned_signal_1d)
        if norm_val > 0:
            cleaned_signal_1d = cleaned_signal_1d / norm_val
            
        U_denoised[:, j] = cleaned_signal_1d

    print("Step 3: Reconstructing intermediate ANSSD data...")
    anssd_intermediate = U_denoised @ np.diag(S) @ Vt
    
    print("Step 4: Applying final f-x MSSA on ANSSD output...")
    # Pass through the fixed MSSA function
    final_anssd_denoised = mssa_fx_denoise(anssd_intermediate, fs=fs, L=35, rank_r=7, fmax=60.0)

    save_npy("data/synthetic/anssd_denoised.npy", final_anssd_denoised)
    
    # Calculate Final Metrics
    snr_noisy = compute_snr(weak, noisy)
    snr_anssd = compute_snr(weak, final_anssd_denoised)
    
    print(f"SNR input (weak vs noisy): {snr_noisy:.4f} dB")
    print(f"SNR after ANSSD + MSSA (weak vs denoised): {snr_anssd:.4f} dB")
    print(f"Improvement: {snr_anssd - snr_noisy:.4f} dB")
    
    plot_section(final_anssd_denoised, "Fig. 4(b) Denoised Data Using ANSSD",
                 save_relpath="results/synthetic_results/fig4b_anssd.png")