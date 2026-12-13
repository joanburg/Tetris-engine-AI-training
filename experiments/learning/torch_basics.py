import torch

from environment.features import extract_features
from game.engine import TetrisEngine

engine = TetrisEngine(seed=42)

afterstates = engine.get_afterstates()

actions = list(afterstates.keys())

feature_vectors = []

for result in afterstates.values():
    extracted_features = extract_features(result.board)
    feature_vectors.append([*extracted_features, result.lines_cleared])

feature_matrix = torch.tensor(feature_vectors, dtype=torch.float32)
heuristic_weights = torch.tensor([-0.5, -1.0, -0.3, 2.0], dtype=torch.float32)
evaluation = feature_matrix @ heuristic_weights
best_action_idx = torch.argmax(evaluation).item()
best_action = actions[best_action_idx]

print("Feature matrix shape:", feature_matrix.shape)
print("Evaluation shape:", evaluation.shape)
print("Best action:", best_action)
print("Best value:", evaluation[best_action_idx].item())
