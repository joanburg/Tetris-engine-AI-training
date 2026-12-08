from dataclasses import dataclass
from collections import deque
import random

import numpy as np


@dataclass(frozen=True)
class Transition:
    features: np.ndarray
    reward: float
    next_features: np.ndarray
    terminated: bool


class ReplayBuffer:

    def __init__(self, capacity: int = 10000, seed: int | None = None):
        if capacity < 1:
            raise ValueError("Capacity can't be less than 1.")
        
        self._buffer = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def add(self, transition: Transition) -> None:
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return self._rng.sample(list(self._buffer), batch_size)

    def __len__(self) -> int:
        return len(self._buffer)