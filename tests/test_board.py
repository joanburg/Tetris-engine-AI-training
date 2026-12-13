import numpy as np

from game.board import Board


def test_default_dimensions():
    board = Board()

    assert board.rows == 20
    assert board.cols == 10


def test_custom_dimensions():
    board = Board(rows=15, cols=5)

    assert board.rows == 15
    assert board.cols == 5


def test_initial_state():
    board = Board()

    assert np.all(board._grid == 0)
    assert board._grid.dtype == np.uint8


def test_reset():
    board = Board()
    board._grid[0, 0] = 1
    board.reset()

    assert np.all(board._grid == 0)


def test_copy():
    board = Board()
    board._grid[0, 0] = 1
    copied_board = board.copy()

    assert copied_board.rows == board.rows
    assert copied_board.cols == board.cols
    assert np.array_equal(copied_board._grid, board._grid)


def test_copy_independence():
    board = Board()
    board._grid[0, 0] = 1
    copied_board = board.copy()
    copied_board._grid[0, 0] = 0

    assert board._grid[0, 0] == 1
    assert copied_board._grid[0, 0] == 0


def test_str_representation():
    board = Board(3, 4)
    board._grid[0, 0] = 1
    expected_str = "#...\n....\n...."
    assert str(board) == expected_str
