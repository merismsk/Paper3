import torch
import torch.nn as nn


class GRUController(nn.Module):
    """GRU-based causal controller with temporal memory.

    Processes the reference window sequentially, capturing temporal
    dynamics that MLP/CNN miss. Critical for real acoustic paths
    where the relationship between reference and disturbance spans
    many milliseconds.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 2, output_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) flattened reference window.
               Reshaped to (batch, seq_len, 1) for GRU processing.
        Returns:
            (batch, 1) predicted anti-noise sample.
        """
        # Reshape flat window to sequence: (B, filter_order) -> (B, filter_order, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (B, L, 1)
        output, _ = self.gru(x)  # (B, L, hidden_dim)
        last_hidden = output[:, -1, :]  # (B, hidden_dim) - last time step
        return self.fc(last_hidden)


class MLPController(nn.Module):
    """MLP-based ANC controller.

    Takes a windowed reference signal and predicts one anti-noise sample.
    """

    def __init__(self, input_dim: int, hidden_dims: list = None, output_dim: int = 1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) reference signal window.
        Returns:
            (batch, 1) predicted anti-noise sample.
        """
        return self.net(x)


class CNN1DController(nn.Module):
    """1D CNN controller for ANC.

    Processes temporal reference signal windows using 1D convolutions.
    Channel dimension maps to sensor modalities (1 for single, 2 for multi-modal).
    """

    def __init__(self, in_channels: int, filter_order: int,
                 hidden_channels: list = None, output_dim: int = 1):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = [32, 64]

        conv_layers = []
        c_in = in_channels
        for c_out in hidden_channels:
            conv_layers.extend([
                nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
            ])
            c_in = c_out
        self.conv = nn.Sequential(*conv_layers)
        # Global average pooling + FC
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels[-1], 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, filter_order) reference windows.
        Returns:
            (batch, 1) predicted anti-noise sample.
        """
        features = self.conv(x)  # (batch, C_out, L)
        pooled = features.mean(dim=-1)  # (batch, C_out) global avg pool
        return self.fc(pooled)
