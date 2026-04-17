import numpy as np
from .noise import generate_noise
from .paths import generate_acoustic_path, generate_secondary_path, apply_path, estimate_secondary_path
from .sensors import MicrophoneSensor, AccelerometerSensor


class ANCEnvironment:
    """Complete ANC simulation environment with physically correct error computation.

    Signal flow:
        Noise Source -> Primary Path P(z) -> Disturbance d(n) at error mic
        Noise Source -> Reference Mic x(n)
        Noise Source -> Accelerometer a(n)
        Controller output y(n) -> Secondary Path S(z) -> Anti-noise at error mic
        Error: e(n) = d(n) - S(z){y(n)}
    """

    def __init__(self, config: dict):
        self.config = config
        sim = config['simulation']
        self.fs = sim['fs']
        self.duration = sim['duration']
        self.N = int(self.fs * self.duration)
        self.seed = sim['seed']
        self.rng = np.random.default_rng(self.seed)

        # Generate acoustic paths
        p_cfg = sim['primary_path']
        s_cfg = sim['secondary_path']
        self.primary_path = generate_acoustic_path(
            p_cfg['order'], p_cfg['delay_samples'], p_cfg['decay_rate'], self.rng
        )
        self.secondary_path = generate_secondary_path(
            s_cfg['order'], s_cfg['delay_samples'], s_cfg['decay_rate'], self.rng
        )
        self.secondary_path_estimate = estimate_secondary_path(self.secondary_path, 0.0, self.rng)

        # Initialize sensors
        sens = sim['sensors']
        self.mic = MicrophoneSensor(sens['mic_noise_std'], self.rng)
        self.accel = AccelerometerSensor(
            sens['accel_noise_std'], sens['accel_lowpass_cutoff'],
            self.fs, sens['vibration_coupling'], self.rng
        )

        # Noise config
        self.noise_cfg = sim['noise']

    def reset_rng(self, seed: int = None):
        """Reset the random generator for a new scenario."""
        self.rng = np.random.default_rng(seed if seed is not None else self.seed)

    def generate_scenario(self, noise_type: str = None, frequencies: list = None,
                          snr_db: float = None, seed: int = None) -> dict:
        """Generate one complete ANC scenario.

        Returns dict with:
            noise_source: original noise signal
            disturbance: noise at error mic via primary path (before cancellation)
            reference_mic: what the reference microphone observes
            reference_accel: what the accelerometer observes
            primary_path: P(z) coefficients
            secondary_path: S(z) coefficients
            secondary_path_estimate: S_hat(z) coefficients
        """
        if seed is not None:
            scenario_rng = np.random.default_rng(seed)
        else:
            scenario_rng = self.rng

        n_type = noise_type or self.noise_cfg['type']
        freqs = frequencies or self.noise_cfg.get('frequencies', [100, 200])
        snr = snr_db if snr_db is not None else self.noise_cfg.get('snr_db', 20.0)

        # Generate source noise
        noise_source = generate_noise(n_type, self.fs, self.duration, freqs, snr, scenario_rng)

        # Disturbance at error mic via primary path
        disturbance = apply_path(noise_source, self.primary_path)

        # Reference mic observes noise source (direct or near-field)
        reference_mic = self.mic.observe(noise_source)

        # Accelerometer observes structural vibrations
        reference_accel = self.accel.observe(noise_source)

        return {
            'noise_source': noise_source,
            'disturbance': disturbance,
            'reference_mic': reference_mic,
            'reference_accel': reference_accel,
            'primary_path': self.primary_path.copy(),
            'secondary_path': self.secondary_path.copy(),
            'secondary_path_estimate': self.secondary_path_estimate.copy(),
        }

    def compute_error(self, disturbance: np.ndarray, y_cancel: np.ndarray) -> np.ndarray:
        """Compute error signal with physically correct secondary path.

        e(n) = d(n) - S(z){y(n)}
        where S(z) is the true secondary path.
        """
        y_at_error_mic = apply_path(y_cancel, self.secondary_path)
        return disturbance - y_at_error_mic

    def run_online(self, controller, scenario: dict, mode: str = 'mic_only') -> dict:
        """Run ANC in an online (causal, sample-by-sample) loop.

        Args:
            controller: Object with predict(x_buffer, [a_buffer]) -> float
                        and update(error, ...) methods.
            scenario: Output from generate_scenario().
            mode: 'mic_only', 'accel_only', or 'multimodal'.

        Returns dict with:
            error: error signal e(n)
            y_cancel: anti-noise signal
            disturbance: original disturbance for reference
        """
        d = scenario['disturbance']
        x = scenario['reference_mic']
        a = scenario['reference_accel']
        s = scenario['secondary_path']
        N = len(d)
        filter_order = self.config['model']['filter_order']

        y_cancel = np.zeros(N)
        error = np.zeros(N)
        s_len = len(s)

        for n in range(filter_order, N):
            # Build reference buffers (causal: current and past samples)
            x_buf = x[n:n - filter_order:-1] if filter_order > 0 else np.array([x[n]])
            a_buf = a[n:n - filter_order:-1] if filter_order > 0 else np.array([a[n]])

            # Controller predicts anti-noise
            if mode == 'mic_only':
                y_cancel[n] = controller.predict(x_buf)
            elif mode == 'accel_only':
                y_cancel[n] = controller.predict(a_buf)
            elif mode == 'multimodal':
                y_cancel[n] = controller.predict(x_buf, a_buf)

            # Physically correct error: e(n) = d(n) - sum_k s[k]*y[n-k]
            conv_sum = 0.0
            for k in range(min(s_len, n + 1)):
                conv_sum += s[k] * y_cancel[n - k]
            error[n] = d[n] - conv_sum

            # Update controller with error
            if hasattr(controller, 'update'):
                controller.update(error[n], x_buf, a_buf if mode == 'multimodal' else None)

        return {
            'error': error,
            'y_cancel': y_cancel,
            'disturbance': d,
        }
