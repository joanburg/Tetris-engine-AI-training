import random

from game.engine import TetrisEngine


class RandomAgent:

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def choose_action(self, engine: TetrisEngine) -> tuple[int, int]:
        actions = engine.get_legal_actions()

        if not actions:
            raise RuntimeError("No legal actions available")

        return self._rng.choice(actions)