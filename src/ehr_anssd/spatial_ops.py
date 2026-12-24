import numpy as np

def elastic_net_grad(X, alpha):
    """
    Computes the correct gradient of the 1D Elastic Net penalty.
    CRITICAL FIX: Applied along axis=0 (Time/Samples), NOT axis=1.
    """
    # Forward difference along the TIME axis
    diff = np.diff(X, axis=0)
    
    # Smooth L1 derivative to prevent exploding gradients
    eps = 1e-6
    grad_l1 = diff / np.sqrt(diff**2 + eps)
    grad_l2 = diff  
    
    # Combine based on alpha mixing parameter
    mixed_diff = alpha * grad_l1 + (1 - alpha) * grad_l2
    
    # Pad to properly handle the top and bottom temporal boundaries
    padded_diff = np.pad(mixed_diff, ((1, 1), (0, 0)), mode='constant')
    
    # Gradient = top flux - bottom flux
    grad = padded_diff[:-1, :] - padded_diff[1:, :]
    
    return grad