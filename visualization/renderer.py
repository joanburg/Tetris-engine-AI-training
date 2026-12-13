import pygame

from game.engine import TetrisEngine
from game.pieces import get_rotations


CELL_SIZE = 28
MARGIN = 20
PANEL_WIDTH = 240

BACKGROUND = (17, 24, 39)
EMPTY_CELL = (30, 41, 59)
TEXT_COLOR = (241, 245, 249)

PIECE_COLORS = {
    0: EMPTY_CELL,
    1: (34, 211, 238),   # I
    2: (250, 204, 21),   # O
    3: (168, 85, 247),   # T
    4: (34, 197, 94),    # S
    5: (239, 68, 68),    # Z
    6: (59, 130, 246),   # J
    7: (249, 115, 22),   # L
}


class TetrisRenderer:

    def __init__(self, rows: int = 20, cols: int = 10):
        self.rows = rows
        self.cols = cols

        self.panel_x = cols * CELL_SIZE + 2 * MARGIN

        width = self.panel_x + PANEL_WIDTH
        height = rows * CELL_SIZE + 2 * MARGIN

        self.screen = pygame.display.set_mode(
            (width, height)
        )

        pygame.display.set_caption("Tetris AI")

        self.font = pygame.font.Font(None, 25)
        self.title_font = pygame.font.Font(None, 36)

    def draw_board(self, engine: TetrisEngine):

        for row in range(self.rows):
            for col in range(self.cols):

                value = int(engine.board._grid[row, col])
                color = PIECE_COLORS[value]

                rect = pygame.Rect(
                    MARGIN + col * CELL_SIZE,
                    MARGIN + row * CELL_SIZE,
                    CELL_SIZE - 1,
                    CELL_SIZE - 1
                )

                pygame.draw.rect(self.screen, color, rect)

    def draw_text(self, text: str, y: int, title=False):

        font = self.title_font if title else self.font

        surface = font.render(
            text, True, TEXT_COLOR
        )

        self.screen.blit(surface, (self.panel_x, y))

    def draw_current_piece(self, engine: TetrisEngine):

        if engine.game_over:
            return

        piece = engine.current_piece
        shape = get_rotations(piece)[0]
        color = PIECE_COLORS[piece.value]

        preview_cell = 22

        for row in range(shape.shape[0]):
            for col in range(shape.shape[1]):

                if shape[row, col] == 0:
                    continue

                rect = pygame.Rect(
                    self.panel_x + col * preview_cell,
                    230 + row * preview_cell,
                    preview_cell - 1,
                    preview_cell - 1
                )

                pygame.draw.rect(self.screen, color, rect)

    def render(
        self,
        engine: TetrisEngine,
        agent_name: str,
        paused: bool,
        delay_ms: int
    ):
        self.screen.fill(BACKGROUND)

        self.draw_board(engine)

        self.draw_text("TETRIS AI", 20, title=True)
        self.draw_text(f"Agent: {agent_name}", 60)
        self.draw_text(f"Score: {engine.score:,}", 100)
        self.draw_text(f"Lines: {engine.lines_cleared}", 135)
        self.draw_text(f"Pieces: {engine.pieces_placed}", 170)

        self.draw_text("Current piece:", 205)
        self.draw_current_piece(engine)

        speed = 1000 / delay_ms
        self.draw_text(f"Speed: {speed:.1f} pieces/s", 335)

        if engine.game_over:
            status = "GAME OVER"
        elif paused:
            status = "PAUSED"
        else:
            status = "AI PLAYING"

        self.draw_text(status, 375, title=True)

        self.draw_text("Space: Pause / Resume", 440)
        self.draw_text("Up / Down: Speed", 470)
        self.draw_text("R: Restart", 500)
        self.draw_text("Esc: Exit", 530)

        pygame.display.flip()