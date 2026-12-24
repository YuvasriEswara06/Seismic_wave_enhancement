import numpy as np

def huber_prox(V, delta, rho):
    """
    Correct element-wise Huber proximal operator
    Supports matrix delta
    """

    Z = np.zeros_like(V)

    abs_V = np.abs(V)

    # Quadratic region
    mask = abs_V <= delta
    Z[mask] = V[mask] / (1 + 1/rho)

    # Linear region (element-wise safe)
    Z[~mask] = V[~mask] - (delta[~mask] / rho) * np.sign(V[~mask])

    return Z