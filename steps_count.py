import numpy as np
from scipy.signal import find_peaks


def detect_steps(acc_mag, height=1.1, distance=15):
    # Find peaks (steps)
    peaks, _ = find_peaks(acc_mag, height=height, distance=distance)
    steps_col = np.zeros(len(acc_mag), dtype=bool)
    steps_col[peaks] = True
    return steps_col


def detect_steps_custom(acc_mag, window_size=5, pos_threshold=1.1, buffer=15):
    is_peak = np.zeros(len(acc_mag), dtype=bool)
    last_peak = -buffer
    for i in range(window_size, len(acc_mag) - window_size):
        if (
            acc_mag[i] > np.max(acc_mag[i - window_size : i])
            and acc_mag[i] > np.max(acc_mag[i + 1 : i + window_size + 1])
            and acc_mag[i] > pos_threshold
            and (i - last_peak) >= buffer
        ):
            is_peak[i] = True
            last_peak = i
    return is_peak
