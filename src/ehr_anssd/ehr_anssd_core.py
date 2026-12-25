import numpy as np
from .admm import ehr_admm


def run_ehr_anssd(
    U,
    epsilon_matrix,
    delta_scale=1.5,
    alpha=0.001,
    beta=2.0,
    rho1=1.0,
    rho2=1.0,
    max_iter=150,
    tol=1e-4,
    verbose=True,
):
    """
    Run Elastic-Huber Regularized ANSSD (EHR-ANSSD) on the signal-subspace
    left singular vectors U using the exact convergent ADMM solver.

    Parameters
    ----------
    U : np.ndarray, shape (n_samples, rank)
        Top-r left singular vectors from SVD of the seismic section.
    epsilon_matrix : np.ndarray
        MAD-estimated per-column noise standard deviation (1D or 2D broadcastable).
    delta_scale : float
        Multiplier applied to epsilon to set the Huber transition threshold delta.
    alpha : float
        L1 temporal-difference sparsity weight (>= 0) to preserve sharp arrivals.
    beta : float
        L2 temporal-difference smoothness weight (>= 0).
    """
    delta = delta_scale * np.asarray(epsilon_matrix, dtype=np.float64)

    if verbose:
        print(
            f"Running EHR-ANSSD (exact ADMM: delta_scale={delta_scale}, "
            f"alpha={alpha}, beta={beta}, max_iter={max_iter})..."
        )

    return ehr_admm(
        E=U,
        delta=delta,
        alpha=alpha,
        beta=beta,
        rho1=rho1,
        rho2=rho2,
        max_iter=max_iter,
        tol=tol,
        verbose=verbose,
    )
