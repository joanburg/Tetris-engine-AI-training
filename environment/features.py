import numpy as np
from game.board import Board
from game.engine import PlacementResult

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
