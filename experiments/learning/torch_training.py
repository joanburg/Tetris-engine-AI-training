import torch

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

weights = torch.zeros(
    4,
    dtype=torch.float32,
    requires_grad=True
)

optimizer = torch.optim.SGD([weights], lr=0.005)

loss_fn = torch.nn.MSELoss()

for epoch in range(100):
    optimizer.zero_grad()
    predictions = features @ weights
    loss = loss_fn(predictions, targets)
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item()}")

print("Final weights:", weights)
print("Final predictions:", features @ weights)