import numpy as np


def huber_prox(V, delta, rho):
    """
    Exact element-wise proximal operator for the Huber penalty:

        prox_{(1/rho) H_delta}(V) = argmin_Z { H_delta(Z) + (rho / 2) ||Z - V||_2^2 }

    where
        H_delta(z) = 0.5 * z^2                if |z| <= delta
                     delta * (|z| - 0.5*delta) if |z| >  delta

    Derivation shows the transition between quadratic and linear regimes occurs
    at |V| = delta * (1 + 1 / rho), ensuring continuity across the boundary.

    Supports both scalar and array-valued delta broadcastable to V.
    """
    delta_arr = np.broadcast_to(np.asarray(delta, dtype=np.float64), V.shape)
    threshold = delta_arr * (1.0 + 1.0 / rho)

    abs_V = np.abs(V)
    mask = abs_V <= threshold

    Z = np.empty_like(V, dtype=np.float64)
    Z[mask] = V[mask] / (1.0 + 1.0 / rho)
    Z[~mask] = V[~mask] - (delta_arr[~mask] / rho) * np.sign(V[~mask])

    return Z
