import numpy as np


def generate_acoustic_path(order: int, delay_samples: int, decay_rate: float = 0.05,
                           rng: np.random.Generator = None) -> np.ndarray:
    """Generate FIR impulse response modeling an acoustic path.

    Creates a decaying impulse response starting at delay_samples
    with exponential decay plus small random perturbations to simulate
    room/duct acoustics.

    Args:
        order: Length of the FIR filter.
        delay_samples: Initial propagation delay in samples.
        decay_rate: Exponential decay rate.
        rng: Random generator.

    Returns:
        FIR filter coefficients of length `order`.
    """
    if rng is None:
        rng = np.random.default_rng()

    h = np.zeros(order)
    for n in range(delay_samples, order):
        h[n] = np.exp(-decay_rate * (n - delay_samples))
    # Add small random perturbations for realism
    h[delay_samples:] += 0.05 * rng.standard_normal(order - delay_samples)
    # Normalize to unit energy
    energy = np.sqrt(np.sum(h ** 2))
    if energy > 0:
        h /= energy
    return h


def apply_path(signal: np.ndarray, path_coefficients: np.ndarray) -> np.ndarray:
    """Pass a signal through an acoustic path (FIR convolution).

    Output is truncated to same length as input.
    """
    return np.convolve(signal, path_coefficients, mode='full')[:len(signal)]


def generate_secondary_path(order: int, delay_samples: int, decay_rate: float = 0.08,
                            rng: np.random.Generator = None) -> np.ndarray:
    """Generate secondary path S(z) with potentially different characteristics.

    The secondary path (speaker -> error mic) typically has a shorter delay
    and different decay profile than the primary path.
    """
    if rng is None:
        rng = np.random.default_rng()
    h = generate_acoustic_path(order, delay_samples, decay_rate, rng)
    # Add mild phase distortion by shifting some coefficients
    if order > delay_samples + 4:
        h[delay_samples + 2] *= -0.3
        h[delay_samples + 4] *= 0.5
    return h


def estimate_secondary_path(true_path: np.ndarray, mismatch_level: float = 0.0,
                            rng: np.random.Generator = None) -> np.ndarray:
    """Create an estimate of the secondary path with optional mismatch.

    Args:
        true_path: The true secondary path coefficients.
        mismatch_level: Standard deviation of perturbation (0 = perfect estimate).
        rng: Random generator.
    """
    if rng is None:
        rng = np.random.default_rng()
    s_hat = true_path.copy()
    if mismatch_level > 0:
        s_hat += mismatch_level * rng.standard_normal(len(s_hat))
    return s_hat
