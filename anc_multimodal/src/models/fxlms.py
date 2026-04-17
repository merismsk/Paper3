import numpy as np


class FxLMSController:
    """Filtered-X LMS adaptive controller for single-channel ANC.

    Uses the secondary path estimate S_hat(z) for the filtered-x update.
    Includes normalization and output clipping for stability.
    """

    def __init__(self, filter_order: int, mu: float, secondary_path_estimate: np.ndarray):
        self.filter_order = filter_order
        self.mu = mu
        self.s_hat = secondary_path_estimate
        self.s_len = len(secondary_path_estimate)
        self.w = np.zeros(filter_order)
        # Circular buffer for reference signal (for filtered-x computation)
        self.x_buf = np.zeros(filter_order + self.s_len)
        self.buf_idx = 0

    def reset(self):
        self.w = np.zeros(self.filter_order)
        self.x_buf = np.zeros(self.filter_order + self.s_len)
        self.buf_idx = 0

    def predict(self, x_buffer: np.ndarray) -> float:
        """Compute anti-noise output: y(n) = w^T * x(n)."""
        y = float(np.dot(self.w, x_buffer[:self.filter_order]))
        # Clip output to prevent divergence
        return np.clip(y, -10.0, 10.0)

    def update(self, error: float, x_buffer: np.ndarray, a_buffer: np.ndarray = None):
        """FxLMS weight update: w += 2 * mu * e(n) * x'(n) / (||x'||^2 + eps).

        x'(n) is the reference signal filtered through S_hat(z).
        Uses normalized step size for stability.
        """
        # Push newest sample into buffer (shift right, insert at front)
        self.x_buf[1:] = self.x_buf[:-1]
        self.x_buf[0] = x_buffer[0]

        # Vectorized filtered-x: convolve x_buf with s_hat (reversed)
        # x'[i] = sum_k s_hat[k] * x_buf[i+k] for each filter tap i
        buf_slice = self.x_buf[:self.filter_order + self.s_len - 1]
        x_filtered = np.convolve(buf_slice, self.s_hat[::-1], mode='valid')[:self.filter_order]

        # Normalized step size for stability
        power = np.dot(x_filtered, x_filtered) + 1e-6
        step = self.mu / power

        # Weight update with leakage for stability
        leakage = 0.9999
        self.w = leakage * self.w + 2.0 * step * error * x_filtered

        # Clip weights to prevent explosion
        max_w = 10.0
        self.w = np.clip(self.w, -max_w, max_w)


class MultiModalFxLMS:
    """Multi-modal FxLMS with parallel adaptive filters for mic + accelerometer.

    Late fusion: y(n) = w_audio^T * x(n) + w_vib^T * a(n)
    Both filter banks are updated independently using the shared error signal.
    """

    def __init__(self, filter_order: int, mu_audio: float, mu_vib: float,
                 secondary_path_estimate: np.ndarray):
        self.audio_ctrl = FxLMSController(filter_order, mu_audio, secondary_path_estimate)
        self.vib_ctrl = FxLMSController(filter_order, mu_vib, secondary_path_estimate)

    def reset(self):
        self.audio_ctrl.reset()
        self.vib_ctrl.reset()

    def predict(self, x_buffer: np.ndarray, a_buffer: np.ndarray = None) -> float:
        """Combined output from both branches."""
        y_audio = self.audio_ctrl.predict(x_buffer)
        y_vib = self.vib_ctrl.predict(a_buffer) if a_buffer is not None else 0.0
        return np.clip(y_audio + y_vib, -10.0, 10.0)

    def update(self, error: float, x_buffer: np.ndarray, a_buffer: np.ndarray = None):
        """Update both filter banks with the shared error."""
        self.audio_ctrl.update(error, x_buffer)
        if a_buffer is not None:
            self.vib_ctrl.update(error, a_buffer)
