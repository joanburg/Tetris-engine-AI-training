import torch
from torch import nn


class SimpleNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(4, 8)
        self.activation = nn.ReLU()
        self.output = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden(x)
        x = self.activation(x)
        x = self.output(x)

        return x.squeeze(-1)



features = torch.tensor([
    [6,  1, 6, 0],
    [8,  0, 3, 1],
    [11, 1, 4, 0]
], dtype=torch.float32)

targets = torch.tensor([
    -5.8,
    -2.9,
    -7.7
], dtype=torch.float32)

torch.manual_seed(42)

model = SimpleNetwork()

optimizer = torch.optim.SGD(model.parameters(), lr=0.005)

loss = nn.MSELoss()

for epoch in range(300):
    optimizer.zero_grad()
    predictions = model(features)
    loss_value = loss(predictions, targets)
    loss_value.backward()
    optimizer.step()
    if epoch % 30 == 0:
        print(f"Epoch {epoch}: Loss = {loss_value.item()}")

with torch.no_grad():
    print("Final predictions:", model(features))
    print("Targets:", targets)