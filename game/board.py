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