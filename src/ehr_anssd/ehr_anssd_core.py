import numpy as np
from .admm import ehr_admm

def run_ehr_anssd(U, epsilon_matrix):
    """
    U: Left singular vectors (N x M)
    epsilon_matrix: from your MAD estimator
    """
    # Tamed the multiplier so we don't accidentally erase weak signals
    delta = 1.5 * epsilon_matrix  

    print("Running EHR-ANSSD (Temporal Elastic-Huber)...")

    U_denoised = ehr_admm(
        E=U,
        delta=delta,
        # Balanced alpha: enough L1 to preserve sharp wave onsets, 
        # enough L2 to keep the wave smooth.
        alpha=2.5,     
        rho=1.0,
        max_iter=50
    )

    return U_denoised