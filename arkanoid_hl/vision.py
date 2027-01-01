"""Decode one RGB frame into objects. Colours were read off probe screenshots."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEFT, RIGHT, TOP = 8, 184, 8
PADDLE_ROWS = (212, 217)  # a 4px ball cannot hide both
COLS, ROWS, CELL_W, CELL_H, GRID_Y = 11, 12, 16, 8, 24
EMPTY, SOFT, HARD, SOLID = 0, 1, 2, 3  # one hit, several hits, unbreakable


def _code(r: int, g: int, b: int) -> int:
    return r << 16 | g << 8 | b


_BRICKS = {
    _code(240, 240, 240): SOFT, _code(240, 144, 32): SOFT, _code(64, 208, 240): SOFT,
    _code(64, 208, 48): SOFT, _code(224, 48, 32): SOFT, _code(48, 80, 240): SOFT,
    _code(240, 96, 208): SOFT, _code(240, 224, 48): SOFT,
    _code(152, 152, 160): HARD, _code(184, 152, 16): SOLID,
}  # fmt: skip
_CAPSULES = {
    _code(250, 120, 10): "S", _code(10, 250, 110): "C", _code(250, 10, 60): "L",
    _code(10, 90, 250): "E", _code(10, 230, 250): "D", _code(250, 10, 230): "B",
    _code(120, 120, 130): "P",
}  # fmt: skip
_PADDLES = {_code(200, 64, 64): "", _code(64, 200, 64): "C", _code(64, 64, 200): "L"}
_ENEMY = _code(150, 40, 180)
_MOVER_RED = bytes(r in {c >> 16 for c in (*_CAPSULES, _ENEMY)} for r in range(256))
_WEIGHTS = np.array([1 << 16, 1 << 8, 1])
# Four probes per brick: a 4px ball cannot cover them all.
_PY = (GRID_Y + CELL_H * np.arange(ROWS)[:, None, None] + np.array([1, 1, 5, 5]))
_PX = (LEFT + CELL_W * np.arange(COLS)[None, :, None] + np.array([1, 13, 1, 13]))


@dataclass
class Scene:
    balls: list[tuple[float, float]] = field(default_factory=list)
    paddle: float = 96.0
    half: float = 8.0
    power: str = ""
    capsule: tuple[str, float, float] | None = None
    enemies: list[tuple[float, float]] = field(default_factory=list)
    gate: bool = False
    bricks: np.ndarray = field(default_factory=lambda: np.zeros((ROWS, COLS), np.uint8))


class Vision:
    def __init__(self) -> None:
        self._bricks = np.zeros((ROWS, COLS), np.uint8)
        self._wall = b""

    def __call__(self, obs: np.ndarray) -> Scene:
        scene = Scene(bricks=self._read_bricks(obs), balls=self._read_balls(obs))
        for row in obs[PADDLE_ROWS, LEFT:RIGHT] @ _WEIGHTS:
            for code, power in _PADDLES.items():
                xs = np.flatnonzero(row == code)
                if xs.size and xs[-1] - xs[0] >= 2 * scene.half - 1:
                    scene.paddle = float(LEFT + (xs[0] + xs[-1] + 1) / 2)
                    scene.half = float((xs[-1] - xs[0] + 1) / 2)
                    scene.power = power
        scene.gate = int(obs[PADDLE_ROWS[0], RIGHT + 2] @ _WEIGHTS) in _CAPSULES
        self._read_movers(obs, scene)
        return scene

    def _read_bricks(self, obs: np.ndarray) -> np.ndarray:
        # The wall rarely changes between frames, so skip identical pixels.
        wall = obs[GRID_Y : GRID_Y + ROWS * CELL_H, LEFT:RIGHT].tobytes()
        if wall == self._wall:
            return self._bricks
        self._wall = wall
        codes = obs[_PY, _PX] @ _WEIGHTS
        known = np.zeros(codes.shape, np.uint8)
        for code, kind in _BRICKS.items():
            known[codes == code] = kind
        kind = known.max(axis=2)
        # A cell that shows neither brick nor background is hidden: keep memory.
        clear = (codes == 0).any(axis=2)
        self._bricks = np.where(kind > 0, kind, np.where(clear, 0, self._bricks))
        return self._bricks

    @staticmethod
    def _read_balls(obs: np.ndarray) -> list[tuple[float, float]]:
        # Every 4x4 ball covers an even row and column; only balls reach 255.
        half = obs[::2, ::2, 1]
        ys, xs = np.divmod(np.flatnonzero(np.frombuffer(half.tobytes(), np.uint8) == 255), half.shape[1])
        balls: list[tuple[float, float]] = []
        while xs.size:
            near = (abs(xs - xs[0]) < 2) & (ys - ys[0] < 2)
            x, y = 2 * int(xs[near].min()) - 1, 2 * int(ys[0]) - 1
            j, i = np.nonzero(obs[y : y + 6, x : x + 6, 1] == 255)
            balls.append((float(x + i.mean() + 0.5), float(y + j.mean() + 0.5)))
            xs, ys = xs[~near], ys[~near]
        return balls

    @staticmethod
    def _read_movers(obs: np.ndarray, scene: Scene) -> None:
        # The red channel alone separates enemies and capsules from the rest.
        grid = obs[::3, LEFT:RIGHT:3, 0]
        hits = np.flatnonzero(np.frombuffer(grid.tobytes().translate(_MOVER_RED), np.uint8))
        points = [(3 * j, LEFT + 3 * i) for j, i in (divmod(int(h), grid.shape[1]) for h in hits)]
        for y, x in points:
            code = int(obs[y, x] @ _WEIGHTS)
            if code == _ENEMY:
                if all(abs(x - ex) > 12 or abs(y - ey) > 12 for ex, ey in scene.enemies):
                    scene.enemies.append(_centre(obs, x, y, code, 12))
            elif code in _CAPSULES and scene.capsule is None:
                scene.capsule = (_CAPSULES[code], *_centre(obs, x, y, code, 14))


def _centre(obs: np.ndarray, x: int, y: int, code: int, size: int) -> tuple[float, float]:
    y0, x0 = max(0, y - size), max(0, x - size)
    j, i = np.nonzero(obs[y0 : y + size, x0 : x + size] @ _WEIGHTS == code)
    return float(x0 + (i.min() + i.max() + 1) / 2), float(y0 + (j.min() + j.max() + 1) / 2)
