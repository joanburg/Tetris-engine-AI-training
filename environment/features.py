import numpy as np
from game.board import Board
from game.engine import PlacementResult
from dataclasses import dataclass
from game.engine import TetrisEngine


@dataclass(frozen=True)
class ActionCandidates:
    actions: tuple[tuple[int, int], ...]
    features: np.ndarray


def get_column_heights(board: Board) -> np.ndarray:
    occupied = board._grid != 0

    non_empty = np.any(occupied, axis=0)
    first_occupied = np.argmax(occupied, axis=0)

    return np.where(
        non_empty,
        board.rows - first_occupied,
        0
    )

def get_aggregate_height(board: Board) -> int:
    return np.sum(get_column_heights(board))

def count_holes(board: Board) -> int:
    return get_aggregate_height(board) - np.count_nonzero(board._grid)

def get_bumpiness(board: Board) -> int:
    heights = get_column_heights(board)
    return np.sum(np.abs(np.diff(heights)))

def extract_features(board: Board) -> np.ndarray:
    heights = get_column_heights(board)

    aggregate_height = np.sum(heights)
    holes = aggregate_height - np.count_nonzero(board._grid)
    bumpiness = np.sum(np.abs(np.diff(heights)))

    return np.array([
        aggregate_height,
        holes,
        bumpiness
    ], dtype=np.float32)


def extract_afterstate_features(result: PlacementResult) -> np.ndarray:
    return np.array([
        *extract_features(result.board),
        result.lines_cleared
    ], dtype=np.float32)

def get_action_candidates(engine: TetrisEngine) -> ActionCandidates:
    afterstates = engine.get_afterstates()

    if not afterstates:
        return ActionCandidates(
            actions=(),
            features=np.empty((0, 4), dtype=np.float32),
        )

    actions = tuple(afterstates.keys())
    features = extract_batch_features(list(afterstates.values()))

    return ActionCandidates(
        actions=actions,
        features=features,
    )

def extract_batch_features(
    results: list[PlacementResult]
) -> np.ndarray:
    if not results:
        return np.empty((0, 4), dtype=np.float32)

    boards = np.stack([
        result.board._grid
        for result in results
    ])
    _, rows, _ = boards.shape

    occupied = boards != 0
    non_empty = np.any(occupied, axis=1)
    first_occupied = np.argmax(occupied, axis=1)
    heights = np.where(non_empty, rows - first_occupied, 0)

    aggregate_heights = np.sum(heights, axis=1)

    holes = aggregate_heights - np.count_nonzero(boards, axis=(1, 2))

    bumpiness = np.sum(np.abs(np.diff(heights, axis=1)), axis=1)

    lines_cleared = np.array([result.lines_cleared for result in results])

    return np.column_stack((
        aggregate_heights,
        holes,
        bumpiness,
        lines_cleared
    )).astype(np.float32)