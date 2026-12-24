import numpy as np

def compute_snr(clean, test):
    noise = clean - test
    snr = 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))
    return snr