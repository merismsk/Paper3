import numpy as np
from scipy.signal import butter, sosfilt


def noise_reduction_db(d: np.ndarray, e: np.ndarray) -> float:
    """Compute noise reduction in dB.

    NR(dB) = 10 * log10(mean(d^2) / mean(e^2))

    Args:
        d: Disturbance signal (before cancellation).
        e: Error signal (after cancellation).
    """
    power_before = np.mean(d ** 2)
    power_after = np.mean(e ** 2)
    return 10.0 * np.log10(power_before / (power_after + 1e-10))


def mse(d: np.ndarray, e: np.ndarray) -> float:
    """Mean squared error of the residual."""
    return float(np.mean(e ** 2))


def convergence_time(error_history: np.ndarray, threshold_db: float, fs: int,
                     window_size: int = 256) -> float:
    """Time (seconds) for error power to drop below threshold.

    Uses a sliding window to compute instantaneous power.

    Args:
        error_history: Error signal over time.
        threshold_db: NR threshold in dB to consider "converged".
        fs: Sampling rate.
        window_size: Sliding window for power estimation.

    Returns:
        Convergence time in seconds, or -1.0 if not converged.
    """
    N = len(error_history)
    if N < window_size:
        return -1.0

    # Reference power from first window (before adaptation kicks in)
    ref_power = np.mean(error_history[:window_size] ** 2)
    if ref_power < 1e-12:
        return 0.0

    for i in range(window_size, N - window_size):
        current_power = np.mean(error_history[i:i + window_size] ** 2)
        nr = 10.0 * np.log10(ref_power / (current_power + 1e-10))
        if nr >= threshold_db:
            return i / fs
    return -1.0


def segmental_nr_db(d: np.ndarray, e: np.ndarray, segment_len: int) -> np.ndarray:
    """Compute NR in non-overlapping segments.

    Returns array of NR values, one per segment.
    """
    N = min(len(d), len(e))
    num_segments = N // segment_len
    nr_values = np.zeros(num_segments)
    for i in range(num_segments):
        start = i * segment_len
        end = start + segment_len
        d_seg = d[start:end]
        e_seg = e[start:end]
        nr_values[i] = noise_reduction_db(d_seg, e_seg)
    return nr_values


def frequency_band_nr(d: np.ndarray, e: np.ndarray, fs: int,
                      bands: list = None) -> dict:
    """Compute NR per frequency band using bandpass filtering.

    Args:
        d: Disturbance signal.
        e: Error signal.
        fs: Sampling rate.
        bands: List of (low_hz, high_hz) tuples. Defaults to
               [(20, 200), (200, 1000), (1000, 4000)].

    Returns:
        Dict mapping band label to NR in dB.
    """
    if bands is None:
        bands = [(20, 200), (200, 1000), (1000, 4000)]

    nyquist = fs / 2.0
    results = {}
    for low, high in bands:
        label = f"{low}-{high}Hz"
        low_n = max(low / nyquist, 0.001)
        high_n = min(high / nyquist, 0.999)
        if low_n >= high_n:
            results[label] = 0.0
            continue
        sos = butter(4, [low_n, high_n], btype='bandpass', output='sos')
        d_band = sosfilt(sos, d)
        e_band = sosfilt(sos, e)
        results[label] = noise_reduction_db(d_band, e_band)
    return results
