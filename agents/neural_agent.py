import torch
import numpy as np
import random

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from environment.features import extract_afterstate_features, FEATURE_COUNTS, ActionCandidates, get_action_candidates


class NeuralAgent:

    def __init__(
      self,
       model: AfterstateNetwork,
       seed: int | None = None,
        feature_set: str = "basic"
    ):
       if feature_set not in FEATURE_COUNTS:
           raise ValueError(f"Unknown feature set: {feature_set}")
    
       if model.input_dim != FEATURE_COUNTS[feature_set]:
          raise ValueError(
              "Model input dimension does not match feature set."
          )
    
       self.model = model
       self.feature_set = feature_set
       self._rng = random.Random(seed)

    def choose_action(
        self,
        engine: TetrisEngine,
        epsilon: float = 0.0,
        candidates: ActionCandidates | None = None
    ) -> tuple[int, int]:

        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")

        if candidates is not None:
            if candidates.feature_set != self.feature_set:
                raise ValueError("Incompatible candidate feature set.")

        if self._rng.random() < epsilon:
            actions = (
                candidates.actions
                if candidates is not None
                else engine.get_legal_actions()
            )

            if not actions:
                raise ValueError("No valid actions available.")

            return self._rng.choice(actions)

        if candidates is None:
            candidates = get_action_candidates(
                engine,
                feature_set=self.feature_set
            )
            
        if not candidates.actions:
            raise ValueError("No valid actions available.")

        features = torch.from_numpy(candidates.features)

        with torch.no_grad():
            values = self.model(features)
            best_action_idx = torch.argmax(values).item()
            return candidates.actions[best_action_idx]