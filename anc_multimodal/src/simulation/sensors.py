import numpy as np
from scipy.signal import butter, sosfilt


class MicrophoneSensor:
    """Simulates a microphone sensor with additive Gaussian noise."""

    def __init__(self, noise_std: float = 0.01, rng: np.random.Generator = None):
        self.noise_std = noise_std
        self.rng = rng or np.random.default_rng()

    def observe(self, signal: np.ndarray) -> np.ndarray:
        """Add sensor noise to the signal."""
        noise = self.noise_std * self.rng.standard_normal(len(signal))
        return signal + noise


class AccelerometerSensor:
    """Simulates an accelerometer that captures structural vibrations.

    The accelerometer emphasizes low-frequency components and includes
    vibration coupling from the acoustic field.
    """

    def __init__(self, noise_std: float = 0.02, lowpass_cutoff: float = 500.0,
                 fs: int = 16000, vibration_coupling: float = 0.3,
                 rng: np.random.Generator = None):
        self.noise_std = noise_std
        self.vibration_coupling = vibration_coupling
        self.rng = rng or np.random.default_rng()
        # Design 4th-order Butterworth lowpass filter (SOS form for stability)
        nyquist = fs / 2.0
        normalized_cutoff = min(lowpass_cutoff / nyquist, 0.99)
        self.sos = butter(4, normalized_cutoff, btype='low', output='sos')

    def observe(self, acoustic_signal: np.ndarray,
                vibration_signal: np.ndarray = None) -> np.ndarray:
        """Generate accelerometer observation.

        Args:
            acoustic_signal: The noise source signal (for vibration coupling).
            vibration_signal: Direct structural vibration signal.
                If None, derived from lowpass-filtered acoustic signal.
        """
        if vibration_signal is None:
            vibration_signal = acoustic_signal

        # Low-pass filter to emphasize low-frequency vibrations
        vib_lowpassed = sosfilt(self.sos, vibration_signal)
        # Add coupling from acoustic field
        coupled = vib_lowpassed + self.vibration_coupling * acoustic_signal
        # Add sensor noise
        noise = self.noise_std * self.rng.standard_normal(len(acoustic_signal))
        return coupled + noise
