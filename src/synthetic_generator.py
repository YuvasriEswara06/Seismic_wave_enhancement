import numpy as np
import matplotlib.pyplot as plt
import os


# PAPER PARAMETERS (STRICT)
NUM_TRACES = 101
NUM_SAMPLES = 3000
DT = 0.002  # Sampling interval (1 / 500 Hz)
TIME = np.arange(NUM_SAMPLES) * DT


# RICKER WAVELET
def ricker_wavelet(frequency, length, dt):
    t = np.arange(-length/2, length/2, dt)
    y = (1 - 2*(np.pi*frequency*t)**2) * np.exp(-(np.pi*frequency*t)**2)
    return y


# REFLECTIVITY MODEL (STRICT PAPER STYLE)
# 1 Horizontal + 5 intersecting dipping events
def generate_reflectivity():
    reflectivity = np.zeros((NUM_SAMPLES, NUM_TRACES))

    for i in range(NUM_TRACES):

        #  Horizontal event
        idx = int(1.0 / DT)  # 1 second
        reflectivity[idx, i] = 1.0

        #  Dipping events (intersecting)
        dips = [
            int((1.5 + 0.003*i) / DT),
            int((2.0 - 0.002*i) / DT),
            int((2.5 + 0.0015*i) / DT),
            int((3.0 - 0.0025*i) / DT),
            int((3.5 + 0.002*i) / DT),
        ]

        amplitudes = [0.9, -0.8, 0.7, -0.6, 0.5]

        for d, amp in zip(dips, amplitudes):
            if 0 <= d < NUM_SAMPLES:
                reflectivity[d, i] = amp

    return reflectivity


# SYNTHETIC GENERATION
# Each reflector uses different Ricker frequency
def generate_synthetic():

    reflectivity = generate_reflectivity()

    frequencies = [35, 30, 25, 20, 15, 10]

    data = np.zeros((NUM_SAMPLES, NUM_TRACES))

    for i in range(NUM_TRACES):

        trace = np.zeros(NUM_SAMPLES)

        event_indices = np.where(reflectivity[:, i] != 0)[0]

        for idx, freq in zip(event_indices, frequencies):

            wavelet = ricker_wavelet(freq, 0.128, DT)

            temp = np.zeros(NUM_SAMPLES)
            start = idx - len(wavelet)//2

            for k in range(len(wavelet)):
                if 0 <= start+k < NUM_SAMPLES:
                    temp[start+k] += reflectivity[idx, i] * wavelet[k]

            trace += temp

        data[:, i] = trace

    return data


# SAVE FUNCTION
def save_data(data):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_path = os.path.join(base_dir, "data", "synthetic", "clean.npy")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    np.save(save_path, data)
    print(f"Saved to: {save_path}")


# PLOT FUNCTION
def plot_data(data):
    plt.figure(figsize=(8, 10))
    plt.imshow(data, aspect='auto', cmap='seismic')
    plt.title("Synthetic Seismic (Strict IEEE Replication)")
    plt.xlabel("Channel Number")
    plt.ylabel("Time Samples")
    plt.colorbar()
    plt.show()


# RUN
if __name__ == "__main__":
    synthetic_data = generate_synthetic()
    save_data(synthetic_data)
    plot_data(synthetic_data)