import torch
import torch.nn.functional as F


def mse_loss(error_signal: torch.Tensor) -> torch.Tensor:
    """Mean squared error of residual error signal -- standard ANC objective."""
    return torch.mean(error_signal ** 2)


class SecondaryPathLoss(torch.nn.Module):
    """Differentiable loss that accounts for the secondary path.

    Computes: e = d - conv1d(y, s)
              loss = MSE(e)

    The secondary path is a fixed (non-trainable) Conv1d layer,
    allowing gradients to flow through it to the controller.
    """

    def __init__(self, secondary_path: torch.Tensor):
        """
        Args:
            secondary_path: 1D tensor of S(z) coefficients.
        """
        super().__init__()
        s = secondary_path.flip(0).float()
        # Register as buffer (not a parameter -- not trainable)
        self.register_buffer('s_kernel', s.reshape(1, 1, -1))
        self.pad_len = len(secondary_path) - 1

    def forward(self, y_cancel: torch.Tensor, disturbance: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_cancel: (batch, N) or (batch, 1) anti-noise signal.
            disturbance: (batch, N) or (batch, 1) disturbance at error mic.
        Returns:
            Scalar MSE loss.
        """
        if y_cancel.dim() == 2 and y_cancel.shape[1] == 1:
            # Single sample prediction mode: loss = (d - y)^2 simplified
            # (secondary path convolution needs sequence, so for single samples
            #  we approximate: the trainer handles the full sequence case)
            error = disturbance - y_cancel
            return torch.mean(error ** 2)

        # Sequence mode: convolve y through secondary path
        y_3d = y_cancel.unsqueeze(1)  # (B, 1, N)
        y_filtered = F.conv1d(y_3d, self.s_kernel, padding=self.pad_len)
        y_filtered = y_filtered[:, :, :y_cancel.shape[1]]  # trim to same length
        y_filtered = y_filtered.squeeze(1)  # (B, N)
        error = disturbance - y_filtered
        return torch.mean(error ** 2)
