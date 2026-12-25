import numpy as np
from scipy.sparse import diags


def temporal_diff_matrix(n_samples):
    """
    Build the 1D forward finite-difference operator D_t along the time axis.
    Shape: (n_samples - 1, n_samples).
    """
    e = np.ones(n_samples, dtype=np.float64)
    return diags([-e[:-1], e[:-1]], [0, 1], shape=(n_samples - 1, n_samples), format="csc")


def soft_threshold(X, threshold):
    """Element-wise soft-thresholding operator (proximal operator of L1 norm)."""
    return np.sign(X) * np.maximum(np.abs(X) - threshold, 0.0)


def elastic_net_grad(X, alpha=0.5, beta=None):
    """
    Gradient of the convex 1D temporal Elastic Net penalty:

        R_EN(X) = alpha * ||D_t X||_1 + 0.5 * beta * ||D_t X||_F^2

    Applied along axis=0 (time/samples). If beta is None, alpha is clamped to
    [0, 1] and beta = 1 - alpha so both L1 and L2 weights remain non-negative.
    """
    if beta is None:
        alpha_l1 = float(np.clip(alpha, 0.0, 1.0))
        beta_l2 = 1.0 - alpha_l1
    else:
        alpha_l1 = max(float(alpha), 0.0)
        beta_l2 = max(float(beta), 0.0)

    diff = np.diff(X, axis=0)

    eps = 1e-6
    grad_l1 = diff / np.sqrt(diff**2 + eps)
    grad_l2 = diff

    mixed_diff = alpha_l1 * grad_l1 + beta_l2 * grad_l2
    padded_diff = np.pad(mixed_diff, ((1, 1), (0, 0)), mode="constant")
    return padded_diff[:-1, :] - padded_diff[1:, :]
