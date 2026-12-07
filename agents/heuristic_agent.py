import numpy as np

from game.engine import TetrisEngine, PlacementResult
from environment.features import extract_features


class HeuristicAgent:

    def __init__(
        self,
        line_weight: float = 2.0,
        height_weight: float = -0.5,
        hole_weight: float = -1.0,
        bumpiness_weight: float = -0.3
    ):
        self._line_weight = line_weight

        self._weights = np.array([
            height_weight,
            hole_weight,
            bumpiness_weight
        ], dtype=np.float32)

    def evaluate(self, result: PlacementResult) -> float:
        features = extract_features(result.board)

        board_value = np.dot(features, self._weights)
        line_value = result.lines_cleared * self._line_weight

        return float(board_value + line_value)

    def choose_action(self, engine: TetrisEngine) -> tuple[int, int]:
        afterstates = engine.get_afterstates()
        if not afterstates:
            raise ValueError("No valid afterstates available")
        best_action = max(afterstates, key = lambda action: self.evaluate(afterstates[action]))
        return best_action