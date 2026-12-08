import numpy as np
class Board:
    @property
    def rows(self) -> int:
       return self._grid.shape[0]

    @property
    def cols(self) -> int:
       return self._grid.shape[1]

    def __init__(self, rows: int = 20, cols: int = 10):
        self._grid = np.zeros((rows, cols), dtype=np.uint8)

    def reset(self)  -> None:
        self._grid.fill(0)

    def is_empty(self) -> bool:
        return not np.any(self._grid)
    
    def copy(self) -> "Board":
        other_board = Board(*self._grid.shape)
        other_board._grid[:] = self._grid
        return other_board
    
    def __str__(self) -> str:
        result = []
        for row in self._grid:
            string = ""
            for cell in row:
                if cell == 0:
                    string += "."
                else:
                    string += "#"
            result.append(string)

        return "\n".join(result)

    def can_place(self, shape: np.ndarray, row: int, col: int) -> bool:
        if row < 0 or col < 0 or row + shape.shape[0] > self.rows or col + shape.shape[1] > self.cols:
            return False
        
        height = shape.shape[0]
        width = shape.shape[1]
        region = self._grid[
         row : row + height,
         col : col + width
        ]

        collision = np.any(np.logical_and(region, shape))
        if(collision):
            return False
        return True

    def place(self, shape: np.ndarray, row: int, col: int, value: int = 1) -> None:
        if(self.can_place(shape, row, col)) is False or value < 1 or value > 7:
            raise ValueError("Cannot place shape or value not supported")

        height = shape.shape[0]
        width = shape.shape[1]
        region = self._grid[
         row : row + height,
         col : col + width
        ]

        mask = shape != 0
        region[mask] = value

    def get_drop_row(self, shape: np.ndarray, col: int) -> int | None:
            if not self.can_place(shape, 0, col):
                return None
    
            drop_distance = self.rows - shape.shape[0]
    
            for piece_row, piece_col in np.argwhere(shape != 0):
                cells_below = self._grid[piece_row + 1:, col + piece_col]
                obstacles = np.flatnonzero(cells_below)
    
                if obstacles.size > 0:
                    drop_distance = min(drop_distance, int(obstacles[0]))
    
            return drop_distance

    def clear_lines(self) -> int:
       full_lines = np.all(self._grid, axis=1)
       num_cleared = np.count_nonzero(full_lines)
   
       if num_cleared == 0:
           return 0

       remaining_rows = self._grid[~full_lines]
       new_rows = np.zeros((num_cleared, self.cols), dtype=np.uint8)

       self._grid = np.concatenate((new_rows, remaining_rows), axis=0)
   
       return num_cleared