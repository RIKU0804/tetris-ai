"""pygame renderer for watching the AI play. Imported lazily so the rest of the
package works without pygame installed."""

from .constants import (
    WIDTH, HEIGHT, VISIBLE_HEIGHT, SHAPES, COLORS,
)

VIEW_TOP = HEIGHT - VISIBLE_HEIGHT - 2   # show 2 buffer rows above the field
VIEW_ROWS = HEIGHT - VIEW_TOP

_BG = (14, 15, 22)
_PANEL = (24, 26, 36)
_TEXT = (224, 228, 238)
_DIM = (140, 146, 162)
_ACCENT = (120, 210, 160)


class Renderer:
    def __init__(self, cell=30, preview=5):
        import pygame
        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption("Tetris AI")
        self.cell = cell
        self.preview = preview
        self.pad = 16
        self.field_w = WIDTH * cell
        self.field_h = VIEW_ROWS * cell
        self.panel_w = 6 * cell
        self.width = self.pad * 3 + self.field_w + self.panel_w
        self.height = self.pad * 2 + self.field_h
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.font = pygame.font.SysFont("consolas", 18)
        self.big = pygame.font.SysFont("consolas", 26, bold=True)
        self.small = pygame.font.SysFont("consolas", 15)
        self.clock = pygame.time.Clock()

    # ---- input ----------------------------------------------------------
    def poll(self):
        """Return a dict of control events for this frame."""
        pg = self.pygame
        out = {"quit": False, "toggle_pause": False, "faster": False,
               "slower": False, "restart": False, "step": False}
        for e in pg.event.get():
            if e.type == pg.QUIT:
                out["quit"] = True
            elif e.type == pg.KEYDOWN:
                if e.key in (pg.K_ESCAPE, pg.K_q):
                    out["quit"] = True
                elif e.key == pg.K_SPACE:
                    out["toggle_pause"] = True
                elif e.key in (pg.K_UP, pg.K_EQUALS, pg.K_PLUS):
                    out["faster"] = True
                elif e.key in (pg.K_DOWN, pg.K_MINUS):
                    out["slower"] = True
                elif e.key == pg.K_r:
                    out["restart"] = True
                elif e.key in (pg.K_RIGHT, pg.K_n):
                    out["step"] = True
        return out

    # ---- drawing --------------------------------------------------------
    def _cell_rect(self, gx, gy):
        px = self.pad + gx * self.cell
        py = self.pad + (gy - VIEW_TOP) * self.cell
        return (px, py, self.cell - 1, self.cell - 1)

    def _draw_block(self, gx, gy, color, alpha=255):
        if gy < VIEW_TOP:
            return
        pg = self.pygame
        rect = self._cell_rect(gx, gy)
        surf = pg.Surface((rect[2], rect[3]))
        surf.set_alpha(alpha)
        surf.fill(color)
        self.screen.blit(surf, (rect[0], rect[1]))

    def _draw_mini(self, piece, ox, oy, scale):
        """Draw a small piece glyph anchored at (ox, oy)."""
        color = COLORS[piece]
        for (lx, ly) in SHAPES[piece][0]:
            r = (ox + lx * scale, oy + ly * scale, scale - 2, scale - 2)
            self.pygame.draw.rect(self.screen, color, r, border_radius=3)

    def draw(self, game, colorgrid, last_cells, fps, paused, info):
        pg = self.pygame
        self.screen.fill(_BG)

        # playfield background + grid
        field = pg.Rect(self.pad, self.pad, self.field_w, self.field_h)
        pg.draw.rect(self.screen, COLORS["empty"], field)
        for gx in range(WIDTH + 1):
            x = self.pad + gx * self.cell
            pg.draw.line(self.screen, COLORS["grid"], (x, self.pad), (x, self.pad + self.field_h))
        for gy in range(VIEW_ROWS + 1):
            y = self.pad + gy * self.cell
            pg.draw.line(self.screen, COLORS["grid"], (self.pad, y), (self.pad + self.field_w, y))

        # locked stack
        last = set(last_cells or ())
        for gy in range(VIEW_TOP, HEIGHT):
            row = colorgrid[gy]
            for gx in range(WIDTH):
                piece = row[gx]
                if piece is not None and (gx, gy) not in last:
                    self._draw_block(gx, gy, COLORS[piece])
        # highlight the piece that was just placed
        for (gx, gy) in last:
            self._draw_block(gx, gy, (255, 255, 255))
            if colorgrid[gy][gx] is not None:
                self._draw_block(gx, gy, COLORS[colorgrid[gy][gx]], alpha=210)

        # top-out line (top of the visible field)
        ly = self.pad + (HEIGHT - VISIBLE_HEIGHT - VIEW_TOP) * self.cell
        pg.draw.line(self.screen, (90, 60, 70), (self.pad, ly), (self.pad + self.field_w, ly), 1)

        self._draw_panel(game, fps, paused, info)

        if game.over:
            self._overlay("TOP OUT", "press R to restart")
        elif paused:
            self._overlay("PAUSED", "space to resume")

        pg.display.flip()

    def _draw_panel(self, game, fps, paused, info):
        pg = self.pygame
        x0 = self.pad * 2 + self.field_w
        y = self.pad
        panel = pg.Rect(x0, y, self.panel_w, self.field_h)
        pg.draw.rect(self.screen, _PANEL, panel, border_radius=8)
        cx = x0 + 14
        y += 12

        self._text("HOLD", cx, y, self.small, _DIM); y += 22
        if game.hold:
            self._draw_mini(game.hold, cx + 6, y, self.cell - 6)
        y += (self.cell - 6) * 2 + 10

        self._text("NEXT", cx, y, self.small, _DIM); y += 22
        for p in game.next_pieces(self.preview):
            self._draw_mini(p, cx + 6, y, self.cell - 8)
            y += (self.cell - 8) * 2 + 6

        y += 6
        pps = info.get("pps", 0.0) if info else 0.0
        app = game.attack / game.pieces if game.pieces else 0.0
        stats = [
            ("pieces", game.pieces),
            ("lines", game.lines),
            ("attack", game.attack),
            ("APP", f"{app:.3f}"),
            ("tetris", game.tetrises),
            ("t-spin", game.tspins),
            ("PC", game.perfect_clears),
            ("B2B", game.b2b),
            ("combo", game.combo),
            ("max B2B", game.max_b2b),
            ("speed", f"{pps:.1f}/s"),
        ]
        for label, val in stats:
            self._text(label, cx, y, self.small, _DIM)
            self._text(str(val), x0 + self.panel_w - 14, y, self.font, _TEXT, right=True)
            y += 24

        y += 4
        self._text(f"set {fps:.0f}/s  [space] [↑↓] [r]", cx, y, self.small, _DIM)

    def _text(self, s, x, y, font, color, right=False):
        surf = font.render(str(s), True, color)
        rect = surf.get_rect()
        if right:
            rect.topright = (x, y)
        else:
            rect.topleft = (x, y)
        self.screen.blit(surf, rect)

    def _overlay(self, title, subtitle):
        pg = self.pygame
        surf = pg.Surface((self.field_w, 90))
        surf.set_alpha(220)
        surf.fill((10, 12, 18))
        x = self.pad
        y = self.pad + self.field_h // 2 - 45
        self.screen.blit(surf, (x, y))
        cx = x + self.field_w // 2
        ts = self.big.render(title, True, _ACCENT)
        self.screen.blit(ts, ts.get_rect(center=(cx, y + 32)))
        ss = self.small.render(subtitle, True, _DIM)
        self.screen.blit(ss, ss.get_rect(center=(cx, y + 64)))

    def tick(self, fps_cap=60):
        self.clock.tick(fps_cap)

    def quit(self):
        self.pygame.quit()
