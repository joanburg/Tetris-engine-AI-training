import torch
import numpy as np

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from environment.features import extract_afterstate_features


class NeuralAgent:

    def __init__(self, model: AfterstateNetwork):
        self.model = model

    def choose_action(self, engine: TetrisEngine) -> tuple[int, int]:
        afterstates = engine.get_afterstates()
        if not afterstates:
            raise ValueError("No valid actions available.")
        
        action_keys = list(afterstates.keys())

        feature_vectors = [
            extract_afterstate_features(result)
            for result in afterstates.values()
        ]
        features = torch.from_numpy(np.stack(feature_vectors))

        with torch.no_grad():
            values = self.model(features)
            best_action_idx = torch.argmax(values).item()
            return action_keys[best_action_idx]