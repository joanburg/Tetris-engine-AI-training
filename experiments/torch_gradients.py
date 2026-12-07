import torch

features = torch.tensor(
    [6, 1, 6, 0],
    dtype=torch.float32
)

weights = torch.tensor(
    [-0.5, -1.0, -0.3, 2.0],
    dtype=torch.float32,
    requires_grad=True
)

target = torch.tensor(-4.0)