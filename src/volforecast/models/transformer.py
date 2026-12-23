"""A small transformer on the same inputs and training loop as the LSTM.

Its default size gives about as many parameters as the LSTM, so a difference
between the two comes from the architecture and not from the size.
"""

import torch
from torch import nn

from volforecast.models.neural import output_layer


class TransformerNetwork(nn.Module):
    """A transformer encoder read at the last day of the window.

    Each day is one token. A learned vector per position tells the network how
    many days ago a token is, because attention alone ignores the order. Every
    day of the window is in the past, so attention needs no mask.
    """

    def __init__(
        self,
        window: int,
        n_features: int,
        n_horizons: int,
        width: int = 16,
        n_heads: int = 2,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Linear(n_features, width)
        self.position = nn.Parameter(0.02 * torch.randn(window, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=n_heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.head = output_layer(width, n_horizons)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        days = self.encoder(self.embedding(windows) + self.position)
        return self.head(days[:, -1])
