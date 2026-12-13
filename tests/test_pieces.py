import numpy as np

from game.pieces import PieceType, get_rotations


def test_rotation_counts():
    expected = {
        PieceType.I: 2,
        PieceType.O: 1,
        PieceType.T: 4,
        PieceType.S: 2,
        PieceType.Z: 2,
        PieceType.J: 4,
        PieceType.L: 4,
    }

    for piece, count in expected.items():
        assert len(get_rotations(piece)) == count


def test_rotation_properties():
    for piece in PieceType:
        for rotation in get_rotations(piece):
            assert np.sum(rotation) == 4
            assert np.all(np.isin(rotation, [0, 1]))
            assert rotation.dtype == np.uint8
            assert not rotation.flags.writeable
