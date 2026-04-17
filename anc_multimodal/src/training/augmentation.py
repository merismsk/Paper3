"""Secondary-path mismatch augmentation for robust ANC training.

Trains the model to be robust against secondary path estimation errors
by progressively perturbing S_hat during training (curriculum learning).
"""
import numpy as np
import torch


class MismatchAugmentation:
    """Curriculum-based secondary path mismatch augmentation.

    Progressively increases perturbation of the secondary path estimate
    during training. Early epochs see clean S_hat; later epochs see
    significant mismatch, building robustness.

    Schedule format: {epoch_fraction: mismatch_std}
    Example: {"0.0": 0.0, "0.3": 0.05, "0.6": 0.15, "1.0": 0.25}
    """

    def __init__(self, schedule: dict = None):
        if schedule is None:
            schedule = {"0.0": 0.0, "0.3": 0.05, "0.6": 0.15, "1.0": 0.25}
        # Convert string keys to float
        self.schedule = sorted(
            [(float(k), float(v)) for k, v in schedule.items()],
            key=lambda x: x[0]
        )

    def _interpolate_mismatch(self, epoch_frac: float) -> float:
        """Linearly interpolate mismatch level from schedule."""
        epoch_frac = max(0.0, min(1.0, epoch_frac))
        if epoch_frac <= self.schedule[0][0]:
            return self.schedule[0][1]
        if epoch_frac >= self.schedule[-1][0]:
            return self.schedule[-1][1]
        for i in range(len(self.schedule) - 1):
            t0, v0 = self.schedule[i]
            t1, v1 = self.schedule[i + 1]
            if t0 <= epoch_frac <= t1:
                alpha = (epoch_frac - t0) / (t1 - t0 + 1e-8)
                return v0 + alpha * (v1 - v0)
        return self.schedule[-1][1]

    def perturb_numpy(self, s_path: np.ndarray, epoch_frac: float,
                      rng: np.random.Generator = None) -> np.ndarray:
        """Perturb a secondary path estimate (numpy).

        Applies one of three perturbation types randomly:
        1. Additive Gaussian noise on coefficients
        2. Time-shift (delay change of 1-3 samples)
        3. Gain scaling (0.7-1.3x)

        Args:
            s_path: Secondary path coefficients.
            epoch_frac: Current epoch / total epochs (0 to 1).
            rng: Random generator.
        Returns:
            Perturbed secondary path.
        """
        if rng is None:
            rng = np.random.default_rng()

        mismatch_std = self._interpolate_mismatch(epoch_frac)
        if mismatch_std < 1e-6:
            return s_path.copy()

        s = s_path.copy()
        perturbation = rng.choice(['noise', 'shift', 'gain'])

        if perturbation == 'noise':
            s += mismatch_std * rng.standard_normal(len(s))
        elif perturbation == 'shift':
            shift = rng.integers(-3, 4)  # -3 to +3 samples
            shift = int(np.clip(shift * mismatch_std * 20, -3, 3))
            if shift > 0:
                s = np.concatenate([np.zeros(shift), s[:-shift]])
            elif shift < 0:
                s = np.concatenate([s[-shift:], np.zeros(-shift)])
        elif perturbation == 'gain':
            gain = 1.0 + mismatch_std * rng.standard_normal() * 2
            gain = np.clip(gain, 0.7, 1.3)
            s *= gain

        return s

    def perturb_batch_tensor(self, s_kernel: torch.Tensor, epoch_frac: float,
                             device: torch.device = None) -> torch.Tensor:
        """Perturb the secondary path Conv1d kernel for batch training.

        Args:
            s_kernel: (1, 1, L) Conv1d kernel tensor.
            epoch_frac: Current epoch / total epochs.
            device: Target device.
        Returns:
            Perturbed kernel tensor.
        """
        mismatch_std = self._interpolate_mismatch(epoch_frac)
        if mismatch_std < 1e-6:
            return s_kernel

        noise = torch.randn_like(s_kernel) * mismatch_std
        perturbed = s_kernel + noise

        # Random gain perturbation
        gain = 1.0 + mismatch_std * torch.randn(1, device=s_kernel.device).item() * 2
        gain = max(0.7, min(1.3, gain))
        perturbed = perturbed * gain

        return perturbed
