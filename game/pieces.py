import random
from enum import Enum

import numpy as np


class PieceType(Enum):
    I = 1  # noqa: E741
    O = 2  # noqa: E741
    T = 3
    S = 4
    Z = 5
    J = 6
    L = 7


BASE_SHAPES = {
    PieceType.I: np.array([[1, 1, 1, 1]], dtype=np.uint8),
    PieceType.O: np.array([[1, 1], [1, 1]], dtype=np.uint8),
    PieceType.T: np.array([[0, 1, 0], [1, 1, 1]], dtype=np.uint8),
    PieceType.S: np.array([[0, 1, 1], [1, 1, 0]], dtype=np.uint8),
    PieceType.Z: np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8),
    PieceType.J: np.array([[1, 0, 0], [1, 1, 1]], dtype=np.uint8),
    PieceType.L: np.array([[0, 0, 1], [1, 1, 1]], dtype=np.uint8),
}


def generate_rotations(shape: np.ndarray) -> tuple[np.ndarray, ...]:
    rotations = []
    current_shape = shape

    for _ in range(4):
        if not any(np.array_equal(current_shape, r) for r in rotations):
            rotation = current_shape.copy()
            rotation.setflags(write=False)
            rotations.append(rotation)

        current_shape = np.rot90(current_shape, k=-1)

    return tuple(rotations)


PIECE_ROTATIONS = {
    piece: generate_rotations(shape) for piece, shape in BASE_SHAPES.items()
}


def get_rotations(piece: PieceType) -> tuple[np.ndarray, ...]:
    return PIECE_ROTATIONS[piece]


class PieceBag:
    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._refill()

    def _refill(self) -> None:
        self._pieces = list(PieceType)
        self._rng.shuffle(self._pieces)

    def next_piece(self) -> PieceType:
        if not self._pieces:
            self._refill()
        return self._pieces.pop()

    def reset(self, seed: int | None = None) -> None:
        self._rng.seed(seed)
        self._refill()
