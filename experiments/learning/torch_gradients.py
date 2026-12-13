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

optimizer = torch.optim.SGD([weights], lr=0.005)

optimizer.zero_grad()

prediction = torch.dot(features, weights)
loss = (prediction - target) ** 2

loss.backward()
optimizer.step()

print("Updated weights:", weights)

new_prediction = torch.dot(features, weights)
new_loss = (new_prediction - target) ** 2

print("New prediction:", new_prediction.item())
print("New loss:", new_loss.item())