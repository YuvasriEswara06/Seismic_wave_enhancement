import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import splu

from .huber import huber_prox
from .spatial_ops import temporal_diff_matrix, soft_threshold


def ehr_admm(
    E,
    delta,
    alpha=0.05,
    beta=0.5,
    rho1=1.0,
    rho2=1.0,
    max_iter=100,
    tol=1e-4,
    verbose=True,
):
    """
    Exact convergent ADMM solver for the Elastic-Huber Regularized objective:

        min_S  H_delta(E - S) + alpha * ||D_t S||_1 + beta * ||D_t S||_2^2

    via variable splitting:
        S + Z = E,   D_t S = P

    Every subproblem has a closed-form solution:
      - S-update: exact sparse banded solve (LU-factorized once)
      - Z-update: exact Huber proximal operator
      - P-update: exact L1 soft-thresholding
    """
    E = np.asarray(E, dtype=np.float64)
    delta_arr = np.broadcast_to(np.asarray(delta, dtype=np.float64), E.shape)
    n_samples = E.shape[0]

    alpha = max(float(alpha), 0.0)
    beta = max(float(beta), 0.0)

    D = temporal_diff_matrix(n_samples)
    Dt = D.T.tocsc()
    I = eye(n_samples, format="csc")

    # Pre-factorize the symmetric positive-definite system matrix once
    A = (rho1 * I + (2.0 * beta + rho2) * (Dt @ D)).tocsc()
    solve_A = splu(A).solve

    S = E.copy()
    Z = np.zeros_like(E)
    P = D @ S
    W1 = np.zeros_like(E)
    W2 = np.zeros_like(P)

    norm_E = np.linalg.norm(E) + 1e-12
    norm_DE = np.linalg.norm(D @ E) + 1e-12

    for it in range(max_iter):
        # 1. Exact S-update
        rhs = rho1 * (E - Z - W1) + rho2 * (Dt @ (P - W2))
        S = solve_A(rhs)

        # 2. Exact Z-update (Huber proximal operator)
        Z = huber_prox(E - S - W1, delta_arr, rho1)

        # 3. Exact P-update (soft-thresholding for L1 on temporal differences)
        DS = D @ S
        if alpha > 0.0:
            P = soft_threshold(DS + W2, alpha / rho2)
        else:
            P = DS + W2

        # 4. Scaled dual updates
        r1 = S + Z - E
        r2 = DS - P
        W1 += r1
        W2 += r2

        rel_r1 = np.linalg.norm(r1) / norm_E
        rel_r2 = np.linalg.norm(r2) / norm_DE
        err = max(rel_r1, rel_r2)

        if verbose and (it % 10 == 0 or err < tol):
            print(f"ADMM Iter {it:3d} | r_data: {rel_r1:.2e} | r_diff: {rel_r2:.2e}")

        if err < tol:
            break

    return S
