import numpy as np

from game.board import Board
from game.pieces import PieceType, get_rotations


def original_get_drop_row(board, shape, col):

    if not board.can_place(shape, 0, col):
        return None

    row = 0

    while board.can_place(shape, row + 1, col):
        row += 1

    return row


def main():
    rng = np.random.default_rng(42)
    board = Board()
    comparisons = 0

    for i in range(50):

        board.reset()

        if i > 0:
            start_row = rng.integers(0, board.rows)

            board._grid[start_row:] = rng.integers(
                0, 2,
                size=(board.rows - start_row, board.cols),
                dtype=np.uint8
            )

        for piece in PieceType:
            for shape in get_rotations(piece):
                for col in range(-1, board.cols + 1):

                    expected = original_get_drop_row(
                        board, shape, col
                    )

                    actual = board.get_drop_row(
                        shape, col
                    )

                    assert actual == expected, (
                        f"Board={i}, Piece={piece}, "
                        f"Col={col}, Expected={expected}, "
                        f"Actual={actual}"
                    )

                    comparisons += 1

    print(f"All {comparisons} comparisons passed!")


if __name__ == "__main__":
    main()