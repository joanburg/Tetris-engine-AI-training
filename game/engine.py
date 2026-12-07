from game.board import Board
from game.pieces import PieceType, PieceBag, get_rotations


LINE_SCORES = {
    0: 0,
    1: 100,
    2: 300,
    3: 500,
    4: 800
}


class TetrisEngine:
    @property
    def board(self) -> Board:
       return self._board

    @property
    def lines_cleared(self) -> int:
       return self._lines_cleared

    @property
    def pieces_placed(self) -> int:
       return self._pieces_placed
    
    @property
    def score(self) -> int:
        return self._score

    @property
    def current_piece(self) -> PieceType:
        return self._current_piece

    @property
    def game_over(self) -> bool:
        return self._game_over

    def __init__(self, rows: int = 20, cols: int = 10, seed: int | None = None):
        self._board = Board(rows, cols)
        self._piece_bag = PieceBag(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        self._board.reset()
        self._piece_bag.reset(seed)
        self._current_piece = self._piece_bag.next_piece()
        self._score = 0
        self._lines_cleared = 0
        self._pieces_placed = 0
        self._game_over = self._check_game_over()

    def step(self, rotation: int, col: int) -> int:
        if self._game_over:
            raise RuntimeError("Game is over")
    
        rotations = get_rotations(self._current_piece)
    
        if not 0 <= rotation < len(rotations):
            raise ValueError("Invalid rotation index")
    
        shape = rotations[rotation]
        land_row = self._board.get_drop_row(shape, col)
    
        if land_row is None:
            raise ValueError("Invalid placement")
        
        self._board.place(shape, land_row, col, value=self._current_piece.value)

        lines_cleared = self._board.clear_lines()
    
        self._score += LINE_SCORES[lines_cleared]
        self._lines_cleared += lines_cleared
        self._pieces_placed += 1
    
        self._current_piece = self._piece_bag.next_piece()
        self._game_over = self._check_game_over()
    
        return lines_cleared
    

    def _check_game_over(self) -> bool:
        for shape in get_rotations(self._current_piece):
            for col in range(self._board.cols - shape.shape[1] + 1):
                if self._board.can_place(shape, 0, col):
                    return False
    
        return True