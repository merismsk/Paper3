import numpy as np


def generate_sine_noise(fs: int, duration: float, frequencies: list,
                        amplitudes: list = None, rng: np.random.Generator = None) -> np.ndarray:
    """Generate tonal noise as a sum of sinusoids.

    Args:
        fs: Sampling rate in Hz.
        duration: Duration in seconds.
        frequencies: List of frequencies in Hz.
        amplitudes: List of amplitudes (defaults to 1.0 for each).
        rng: Random generator for phase randomization.
    """
    N = int(fs * duration)
    t = np.arange(N) / fs
    if amplitudes is None:
        amplitudes = [1.0] * len(frequencies)
    if rng is None:
        rng = np.random.default_rng()

    signal = np.zeros(N)
    for freq, amp in zip(frequencies, amplitudes):
        phase = rng.uniform(0, 2 * np.pi)
        signal += amp * np.sin(2 * np.pi * freq * t + phase)
    return signal


def generate_white_noise(fs: int, duration: float, power: float = 1.0,
                         rng: np.random.Generator = None) -> np.ndarray:
    """Generate Gaussian white noise."""
    if rng is None:
        rng = np.random.default_rng()
    N = int(fs * duration)
    return np.sqrt(power) * rng.standard_normal(N)


def generate_mixed_noise(fs: int, duration: float, frequencies: list,
                         snr_db: float = 20.0, rng: np.random.Generator = None) -> np.ndarray:
    """Generate tonal + broadband noise at specified SNR.

    The tonal component is the 'signal' and white noise is added at snr_db below it.
    """
    if rng is None:
        rng = np.random.default_rng()
    tonal = generate_sine_noise(fs, duration, frequencies, rng=rng)
    tonal_power = np.mean(tonal ** 2)
    noise_power = tonal_power / (10 ** (snr_db / 10))
    noise = generate_white_noise(fs, duration, power=noise_power, rng=rng)
    return tonal + noise


def generate_nonstationary_noise(fs: int, duration: float, frequencies: list,
                                 num_segments: int = 4,
                                 rng: np.random.Generator = None) -> np.ndarray:
    """Generate non-stationary noise with time-varying characteristics.

    Splits the signal into segments with different frequency content and
    amplitude, using Hann window crossfade at transitions.
    """
    if rng is None:
        rng = np.random.default_rng()
    N = int(fs * duration)
    segment_len = N // num_segments
    overlap = segment_len // 8  # crossfade length

    signal = np.zeros(N)
    for i in range(num_segments):
        start = i * segment_len
        end = min(start + segment_len + overlap, N)
        seg_duration = (end - start) / fs

        # Vary frequencies and amplitudes per segment
        freq_shift = rng.uniform(0.7, 1.5)
        seg_freqs = [f * freq_shift for f in frequencies]
        amp_scale = rng.uniform(0.3, 1.5)

        seg = amp_scale * generate_sine_noise(fs, seg_duration, seg_freqs, rng=rng)
        # Add random bursts
        if rng.random() > 0.5:
            burst_pos = rng.integers(0, len(seg) - fs // 10)
            burst_len = fs // 10
            seg[burst_pos:burst_pos + burst_len] += amp_scale * 2.0 * rng.standard_normal(burst_len)

        # Apply crossfade
        seg_len = end - start
        if i > 0 and overlap > 0:
            fade_in = np.linspace(0, 1, min(overlap, seg_len))
            seg[:len(fade_in)] *= fade_in
        if i < num_segments - 1 and overlap > 0:
            fade_out = np.linspace(1, 0, min(overlap, seg_len))
            seg[-len(fade_out):] *= fade_out

        signal[start:end] += seg[:end - start]

    # Add low-level broadband
    signal += 0.1 * generate_white_noise(fs, duration, rng=rng)
    return signal


def generate_noise(noise_type: str, fs: int, duration: float,
                   frequencies: list = None, snr_db: float = 20.0,
                   rng: np.random.Generator = None) -> np.ndarray:
    """Factory function to generate noise by type string."""
    if frequencies is None:
        frequencies = [100, 200]
    if rng is None:
        rng = np.random.default_rng()

    generators = {
        'sine': lambda: generate_sine_noise(fs, duration, frequencies, rng=rng),
        'white': lambda: generate_white_noise(fs, duration, rng=rng),
        'mixed': lambda: generate_mixed_noise(fs, duration, frequencies, snr_db, rng=rng),
        'non_stationary': lambda: generate_nonstationary_noise(fs, duration, frequencies, rng=rng),
    }
    if noise_type not in generators:
        raise ValueError(f"Unknown noise type: {noise_type}. Choose from {list(generators.keys())}")
    return generators[noise_type]()
