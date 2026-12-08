import torch
import numpy as np
import random

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from environment.features import extract_afterstate_features


class NeuralAgent:

    def __init__(self, model: AfterstateNetwork, seed: int | None = None):
        self.model = model
        self._rng = random.Random(seed)

    def choose_action(self, engine: TetrisEngine, epsilon: float = 0.0) -> tuple[int, int]:
    
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")
    
        if self._rng.random() < epsilon:
            actions = engine.get_legal_actions()
    
            if not actions:
                raise ValueError("No valid actions available.")
    
            return self._rng.choice(actions)
    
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