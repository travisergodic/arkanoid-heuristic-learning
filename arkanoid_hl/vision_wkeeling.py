"""Decode one frame of the wkeeling game. Colours and sizes were read off screenshots."""

from __future__ import annotations

import numpy as np

from .physics_wkeeling import PixelPhysics
from .world import HARD, SOFT, SOLID, Scene, World

WKEELING = World(
    left=22, right=580, top=170, grid_x=22, grid_y=172, cell_w=43, cell_h=21, cols=13, rows=20,
    ball_r=5, ball_side=4, contact_y=735, paddle_speed=10, aim_shift=4,
    bounce=(-50, -25, -10, 10, 25, 50), speeds=(), serve_speed=8, guns=20,
    pulse=True, match=24, coast=12, capsule_reach=10, unwanted="S", guard=130,
)  # fmt: skip

_KINDS = {
    0xB0B0B0: HARD, 0xC7AD60: SOLID, 0xF52413: SOFT, 0xF6E800: SOFT, 0x016EF7: SOFT,
    0x12F40C: SOFT, 0xE2E2E2: SOFT, 0xFFAC01: SOFT, 0x10D9F6: SOFT, 0xF63BE8: SOFT,
}  # fmt: skip
_WEIGHTS = np.array([1 << 16, 1 << 8, 1])
W = WKEELING
# The flat-coloured band in the middle of each brick.
_PY = W.grid_y + W.cell_h * np.arange(W.rows)[:, None, None] + np.array([12, 12, 12])
_PX = W.grid_x + W.cell_w * np.arange(W.cols)[None, :, None] + np.array([6, 20, 34])
WIDTHS = (39.5, 59.5)  # half the normal and the expanded paddle
_GRID = 6  # coarse step for finding capsules and enemies


class WkeelingVision:
    world = WKEELING
    physics = PixelPhysics

    def __init__(self) -> None:
        self._bricks = np.zeros((W.rows, W.cols), np.uint8)
        self._paddle, self._half = 300.5, 39.5

    def __call__(self, obs: np.ndarray) -> Scene:
        background = np.median(obs[725, 40:560:65].astype(int), axis=0).astype(int)
        scene = Scene(self._read_bricks(obs, int(background @ _WEIGHTS)), self._read_balls(obs))
        self._read_paddle(obs, background, scene)
        self._read_movers(obs, background, scene)
        return scene

    def _read_bricks(self, obs: np.ndarray, background: int) -> np.ndarray:
        codes = obs[_PY, _PX] @ _WEIGHTS
        known = np.zeros(codes.shape, np.uint8)
        for code, kind in _KINDS.items():
            known[codes == code] = kind
        kind = known.max(axis=2)
        clear = (codes == background).any(axis=2)
        # Anything else (a flash, a ball, an enemy) hides the cell: keep memory.
        self._bricks = np.where(kind > 0, kind, np.where(clear, 0, self._bricks))
        return self._bricks

    @staticmethod
    def _is_ball(patch: np.ndarray) -> np.ndarray:
        """The teal and cyan inside of a ball."""
        return (patch[:, :, 0] <= 2) & (patch[:, :, 1] >= 175) & (patch[:, :, 2] >= 190)

    def _read_balls(self, obs: np.ndarray) -> list[tuple[float, float]]:
        ys, xs = np.nonzero(self._is_ball(obs[W.top : 790 : 4, W.left : W.right : 4]))
        balls: list[tuple[float, float]] = []
        for j, i in zip((W.top + 4 * ys).tolist(), (W.left + 4 * xs).tolist(), strict=True):
            if any(abs(i - x) < 8 and abs(j - y) < 8 for x, y in balls):
                continue
            y0, x0 = j - 8, i - 8
            b, a = np.nonzero(self._is_ball(obs[y0 : j + 9, x0 : i + 9]))
            x1, x2, y1, y2 = a.min(), a.max(), b.min(), b.max()
            # The coloured core is 8x8; enemies and capsules have larger teal areas.
            if x2 - x1 <= 8 and y2 - y1 <= 8 and a.size >= 25:
                balls.append((float(x0 + (x1 + x2 + 1) / 2), float(y0 + (y1 + y2 + 1) / 2)))
        return balls

    def _read_paddle(self, obs: np.ndarray, background: np.ndarray, scene: Scene) -> None:
        # Three rows, because the laser paddle has a line in the red of stage 4's background.
        rows = obs[743:752:4, W.left : W.right].astype(int)
        solid = (np.abs(rows - background).sum(axis=2) > 30).any(axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, solid, False]))
        best = None
        for a, b in (W.left + edges).reshape(-1, 2).tolist():
            half = (b - a) / 2
            if half < 25 or (half < 39 and abs(half - self._half) > 3):
                continue  # the paddle folds to 51px while it turns into a laser
            if half in WIDTHS or abs(half - self._half) <= 3:  # 3: growing or shrinking
                fits = [((a + b) / 2, half)]
            else:  # an enemy or ball touches one end, so trust the other
                fits = [(a + self._half, self._half), (b - self._half, self._half)]
            for fit in fits:
                if best is None or abs(fit[0] - self._paddle) < abs(best[0] - self._paddle):
                    best = fit
        if best:
            self._paddle, self._half = best
        scene.paddle, scene.half = self._paddle, self._half
        # Only the laser paddle has no orange-red caps at its ends.
        cap = obs[749, int(self._paddle - self._half) + 12 : int(self._paddle - self._half) + 15].astype(int)
        scene.power = "" if (cap[:, 0] - cap[:, 2] > 100).any() else "L"

    def _read_movers(self, obs: np.ndarray, background: np.ndarray, scene: Scene) -> None:
        """Whatever is not background, brick, ball or paddle: falling capsules, else enemies."""
        coarse = obs[W.top + 2 : 735 : _GRID, W.left + 3 : W.right - 3 : _GRID].astype(np.int16)
        mask = np.abs(coarse - background).sum(axis=2) > 60
        mask[self._covered(mask.shape)] = False
        ys, xs = np.nonzero(mask)
        ys, xs = W.top + 2 + _GRID * ys, W.left + 3 + _GRID * xs
        for x, y in scene.balls:
            away = (abs(xs - x) > 7) | (abs(ys - y) > 7)
            xs, ys = xs[away], ys[away]
        while xs.size:
            near = (abs(xs - xs[0]) <= 42) & (abs(ys - ys[0]) <= 42)
            x0, x1, y0, y1 = xs[near].min(), xs[near].max(), ys[near].min(), ys[near].max()
            centre = float((x0 + x1) / 2), float((y0 + y1) / 2)
            # Capsules are 38x18 pills; enemies are about as tall as wide.
            if x1 - x0 >= 24 and y1 - y0 <= 18 and near.sum() >= 10:
                if scene.capsule is None or centre[1] > scene.capsule[2]:
                    r, g, b = obs[y0 : y1 + 1, x0 : x1 + 1].reshape(-1, 3).T
                    orange = (r > 160) & (g > 72) & (g < 176) & (b < 72)
                    scene.capsule = ("S" if orange.mean() > 0.2 else "?", *centre)
            elif near.sum() >= 8:
                scene.enemies.append(centre)
            xs, ys = xs[~near], ys[~near]

    def _covered(self, shape: tuple[int, int]) -> np.ndarray:
        rows = (W.top + 2 + _GRID * np.arange(shape[0]) - W.grid_y) // W.cell_h
        cols = (W.left + 3 + _GRID * np.arange(shape[1]) - W.grid_x) // W.cell_w
        wall = np.pad(self._bricks > 0, ((0, 2), (0, 1)))
        return wall[np.minimum(rows, W.rows)][:, np.minimum(cols, W.cols)]
