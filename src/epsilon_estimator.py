"""
epsilon_estimator.py
====================
Research Extension: Automatic Noise Level Estimation for ANSSD

RESEARCH GAP ADDRESSED:
    The original IEEE paper (Qian et al., 2024) applies a fixed smoothing
    penalty (alpha) to all singular vector columns without disclosing how
    this value was chosen. This module fills that gap by automatically
    estimating a data-driven noise tolerance (epsilon) for each column
    using the Median Absolute Deviation (MAD) estimator.

REFERENCE FOR MAD ESTIMATOR:
    Donoho, D.L. & Johnstone, I.M. (1994). Ideal spatial adaptation by
    wavelet shrinkage. Biometrika, 81(3), 425-455.

USAGE:
    from epsilon_estimator import estimate_epsilon, estimate_epsilon_matrix
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────
# Core MAD-based epsilon estimator (single 1-D signal)
# ─────────────────────────────────────────────────────────────────

def estimate_epsilon(signal_1d, scale=1.0):
    """
    Automatically estimate the noise tolerance epsilon for a single
    1-D signal using the Median Absolute Deviation (MAD).

    HOW IT WORKS:
        1. Compute the median of the signal.
        2. Measure how far each sample deviates from that median.
        3. Take the median of those deviations (this is the MAD).
        4. Convert MAD to an equivalent Gaussian noise standard
           deviation using the constant 0.6745 (Donoho & Johnstone, 1994).

    WHY MAD AND NOT STANDARD DEVIATION?
        Standard deviation is sensitive to large outliers (e.g. strong
        seismic reflections). MAD ignores them and measures only the
        background noise floor — exactly what epsilon should represent.

    Parameters
    ----------
    signal_1d : np.ndarray
        A 1-D array (one column of the left singular vector matrix U).
    scale : float, optional
        Multiplier to make epsilon stricter (< 1.0) or looser (> 1.0).
        Default is 1.0 (unscaled).

    Returns
    -------
    epsilon : float
        Estimated noise tolerance. Always positive and non-zero.
    """
    if signal_1d.ndim != 1:
        raise ValueError(
            f"estimate_epsilon expects a 1-D array, got shape {signal_1d.shape}. "
            "Pass one column of U at a time."
        )

    # Robust MAD noise estimator using normalized second-order finite
    # differences: d2[i] = (x[i+2] - 2*x[i+1] + x[i]) / sqrt(6).
    # For white Gaussian noise N(0, sigma^2), Var(d2) = sigma^2, while smooth
    # low-frequency signal components (e.g., 10-35 Hz seismic wavelets sampled
    # at 500 Hz) are strongly suppressed so MAD measures only the noise floor.
    # (Variant of Donoho & Johnstone, 1994.)
    if signal_1d.size >= 3:
        detail = np.diff(signal_1d, n=2) / np.sqrt(6.0)
    elif signal_1d.size == 2:
        detail = np.diff(signal_1d, n=1) / np.sqrt(2.0)
    else:
        detail = signal_1d - np.median(signal_1d)

    median_detail = np.median(detail)
    mad = np.median(np.abs(detail - median_detail))

    # Convert MAD to equivalent Gaussian sigma (Phi^{-1}(0.75) ≈ 0.67448975)
    sigma_estimated = mad / 0.67448975

    # Ensure epsilon is never exactly zero (avoids division errors downstream)
    epsilon = scale * max(sigma_estimated, 1e-10)

    return epsilon


# ─────────────────────────────────────────────────────────────────
# Batch estimator: processes every column of U at once
# ─────────────────────────────────────────────────────────────────

def estimate_epsilon_matrix(U_matrix, scale=1.0, verbose=False):
    """
    Compute a per-column epsilon for the entire left singular vector
    matrix U (output of SVD on the seismic data).

    This is the key research contribution: instead of one fixed epsilon
    for all 101 columns, each column gets its own adaptive epsilon based
    on its actual noise content.

    WHY PER-COLUMN?
        Column 1 of U contains the dominant signal component — low noise.
        Column 50 of U may contain mostly noise — high noise.
        A single fixed epsilon is too strict for noisy columns (over-smoothing)
        and too loose for clean columns (under-smoothing).

    Parameters
    ----------
    U_matrix : np.ndarray, shape (N_samples, N_traces)
        Left singular vector matrix from SVD of the seismic data.
    scale : float, optional
        Global scaling factor applied to all epsilon values. Default 1.0.
    verbose : bool, optional
        If True, prints epsilon values for each column. Default False.

    Returns
    -------
    epsilons : np.ndarray, shape (N_traces,)
        One epsilon value per column of U.
    """
    if U_matrix.ndim != 2:
        raise ValueError(
            f"estimate_epsilon_matrix expects a 2-D matrix, "
            f"got shape {U_matrix.shape}."
        )

    n_cols = U_matrix.shape[1]
    epsilons = np.zeros(n_cols)

    for j in range(n_cols):
        epsilons[j] = estimate_epsilon(U_matrix[:, j], scale=scale)
        if verbose:
            print(f"  Column {j+1:>3}/{n_cols}: epsilon = {epsilons[j]:.6f}")

    return epsilons


# ─────────────────────────────────────────────────────────────────
# Summary statistics — useful for your write-up
# ─────────────────────────────────────────────────────────────────

def summarise_epsilons(epsilons):
    """
    Print a summary of the estimated epsilon values across all columns.
    Use this output directly in your research write-up results section.

    Parameters
    ----------
    epsilons : np.ndarray
        Output from estimate_epsilon_matrix().
    """
    print("\n" + "=" * 50)
    print("  Epsilon Estimation Summary")
    print("=" * 50)
    print(f"  Number of columns processed : {len(epsilons)}")
    print(f"  Minimum epsilon             : {epsilons.min():.6f}")
    print(f"  Maximum epsilon             : {epsilons.max():.6f}")
    print(f"  Mean epsilon                : {epsilons.mean():.6f}")
    print(f"  Std deviation of epsilons   : {epsilons.std():.6f}")
    print(f"  Median epsilon              : {np.median(epsilons):.6f}")
    print("=" * 50)
    print("  Interpretation:")
    print("  - Wide range = columns have very different noise levels.")
    print("    Per-column epsilon is strongly justified.")
    print("  - Narrow range = noise is uniform across columns.")
    print("    Per-column epsilon still correct but less critical.")
    print("=" * 50 + "\n")


# ─────────────────────────────────────────────────────────────────
# Quick self-test — run this file directly to verify it works
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    print("Running epsilon_estimator self-test...\n")

    # ── Test 1: single signal ──────────────────────────────────────
    np.random.seed(42)
    clean_signal = np.sin(2 * np.pi * 10 * np.linspace(0, 1, 500))
    noise        = np.random.normal(0, 0.05, 500)   # true sigma = 0.05
    noisy_signal = clean_signal + noise

    eps = estimate_epsilon(noisy_signal)
    print("Test 1 — Single signal")
    print(f"  True noise sigma : 0.050000")
    print(f"  MAD estimate     : {eps:.6f}")
    print(f"  Estimation error : {abs(eps - 0.05):.6f}")
    print(f"  Result: {'PASS' if abs(eps - 0.05) < 0.02 else 'CHECK'}\n")

    # ── Test 2: matrix of columns ──────────────────────────────────
    U_fake          = np.random.normal(0, 1, (3000, 10))
    U_fake[:, 0]   *= 0.01   # first column is very clean
    U_fake[:, -1]  *= 5.0    # last column is very noisy

    epsilons = estimate_epsilon_matrix(U_fake, verbose=False)
    print("Test 2 — Matrix columns (10 columns)")
    print(f"  Epsilon col 1  (clean) : {epsilons[0]:.6f}  <- should be small")
    print(f"  Epsilon col 10 (noisy) : {epsilons[-1]:.6f}  <- should be large")
    print(f"  Result: {'PASS' if epsilons[-1] > epsilons[0] else 'CHECK'}\n")

    # ── Test 3: summary output ─────────────────────────────────────
    print("Test 3 — Summary statistics:")
    summarise_epsilons(epsilons)

    # ── Test 4: load real data if available ───────────────────────
    root       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    noisy_path = os.path.join(root, "data", "synthetic", "noisy.npy")

    if os.path.exists(noisy_path):
        from scipy.linalg import svd as scipy_svd
        noisy_data    = np.load(noisy_path)
        U, S, Vt      = scipy_svd(noisy_data, full_matrices=False)
        real_epsilons = estimate_epsilon_matrix(U, verbose=False)
        print("Test 4 — Real noisy.npy data:")
        summarise_epsilons(real_epsilons)
    else:
        print("Test 4 — noisy.npy not found. Run from project root. Skipping.")