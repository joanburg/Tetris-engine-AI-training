import torch
import numpy as np
import random

from game.engine import TetrisEngine
from models.networks import AfterstateNetwork
from environment.features import extract_afterstate_features
from environment.features import ActionCandidates, get_action_candidates


class NeuralAgent:

    def __init__(self, model: AfterstateNetwork, seed: int | None = None):
        self.model = model
        self._rng = random.Random(seed)

    def choose_action(
        self,
        engine: TetrisEngine,
        epsilon: float = 0.0,
        candidates: ActionCandidates | None = None
    ) -> tuple[int, int]:

        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")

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
            candidates = get_action_candidates(engine)

        if not candidates.actions:
            raise ValueError("No valid actions available.")

        features = torch.from_numpy(candidates.features)

        with torch.no_grad():
            values = self.model(features)
            best_action_idx = torch.argmax(values).item()
            return candidates.actions[best_action_idx]