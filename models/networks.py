import torch
from torch import nn


class AfterstateNetwork(nn.Module):
    def __init__(self, input_dim: int = 4):
        super().__init__()

        self.input_dim = input_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)
