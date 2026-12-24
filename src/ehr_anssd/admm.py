import numpy as np
from .huber import huber_prox
from .spatial_ops import elastic_net_grad

def ehr_admm(E, delta, alpha=0.5, rho=1.0, max_iter=50):
    """
    Stable ADMM solver for EHR-ANSSD
    """
    S = np.copy(E)        
    Z = np.zeros_like(E)  
    Y = np.zeros_like(E)  

    # TUNED PARAMETERS (Matches the new smooth gradient)
    step = 0.005         # Smaller step to protect the SVD wave structure
    relax = 0.5          
    dual_step = 0.5      

    for it in range(max_iter):
        # (1) Z-update (Huber prox)
        V = E - S + Y / rho
        Z = huber_prox(V, delta, rho)

        # (2) S-update 
        target = E - Z + Y / rho
        spatial_grad = elastic_net_grad(S, alpha)

        # Gradient step using the safe, smoothed spatial gradient
        S_new = S + step * (target - S) - step * spatial_grad

        S = (1 - relax) * S + relax * S_new

        # (3) Dual update 
        Y = Y + dual_step * rho * (E - S - Z)

        # Convergence check
        res = E - S - Z
        err = np.linalg.norm(res) / (np.linalg.norm(E) + 1e-10)

        if it % 10 == 0:
            print(f"ADMM Iter {it:2d} | Residual: {err:.6f}")

        if err < 1e-4:
            break

    return S