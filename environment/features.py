import numpy as np
from game.board import Board
from game.engine import PlacementResult
from dataclasses import dataclass
from game.engine import TetrisEngine


FEATURE_COUNTS = {
    "basic": 4,
    "extended": 7,
    "extended_normalized": 7,
}

@dataclass(frozen=True)
class ActionCandidates:
    actions: tuple[tuple[int, int], ...]
    features: np.ndarray
    feature_set: str = "basic"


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

def get_action_candidates(
    engine: TetrisEngine,
    feature_set: str = "basic"
) -> ActionCandidates:

    afterstates = engine.get_afterstates()

    actions = tuple(afterstates.keys())

    features = extract_batch_features(
        list(afterstates.values()),
        feature_set=feature_set
    )

    return ActionCandidates(
        actions=actions,
        features=features,
        feature_set=feature_set
    )

def extract_batch_features(
    results: list[PlacementResult],
    feature_set: str = "basic"
) -> np.ndarray:

    if feature_set not in FEATURE_COUNTS:
        raise ValueError(f"Unknown feature set: {feature_set}")

    if not results:
        return np.empty(
            (0, FEATURE_COUNTS[feature_set]),
            dtype=np.float32
        )

    boards = np.stack([
        result.board._grid
        for result in results
    ])
    _, rows, cols = boards.shape

    occupied = boards != 0
    non_empty = np.any(occupied, axis=1)
    first_occupied = np.argmax(occupied, axis=1)
    heights = np.where(non_empty, rows - first_occupied, 0)

    aggregate_heights = np.sum(heights, axis=1)

    holes = aggregate_heights - np.count_nonzero(boards, axis=(1, 2))

    bumpiness = np.sum(np.abs(np.diff(heights, axis=1)), axis=1)

    lines_cleared = np.array([result.lines_cleared for result in results])

    if feature_set == "basic":
        return np.column_stack((
            aggregate_heights,
            holes,
            bumpiness,
            lines_cleared
        )).astype(np.float32)

    # Extended features
    max_height = np.max(heights, axis=1)

    padded_heights = np.pad(
        heights,
        ((0, 0), (1, 1)),
        constant_values=rows
    )
    left = padded_heights[:, :-2]
    right = padded_heights[:, 2:]
    well_depth = np.sum(
        np.maximum(0, np.minimum(left, right) - heights),
        axis=1
    )

    blocks_above = np.cumsum(occupied, axis=1)
    hole_depth = np.sum(
        np.where(~occupied, blocks_above, 0),
        axis=(1, 2)
    )

    features = np.column_stack((
        aggregate_heights,
        holes,
        bumpiness,
        lines_cleared,
        max_height,
        well_depth,
        hole_depth
    )).astype(np.float32)
    
    if feature_set == "extended_normalized":
        scales = np.array([
            rows * cols,
            rows * cols,
            rows * max(cols - 1, 1),
            4,
            rows,
            rows * cols,
            max(1, cols * (rows**2 // 4))
        ], dtype=np.float32)
    
        features = features / scales
    
    return features