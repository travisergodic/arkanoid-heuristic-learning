"""A small deterministic (given a seed) Arkanoid-style game with RGB observations.

The interface follows Gymnasium: reset(seed) -> obs, info; step(a) -> 5-tuple.
No ROM or original game asset is used. This file is FROZEN for policy work:
change it and every score in results/ stops being comparable (see ENV_VERSION).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .levels import LEVELS

ENV_VERSION = "arkanoid-hl-v1"
WIDTH, HEIGHT = 192, 232
LEFT, RIGHT, TOP = 8, 184, 8
COLS, ROWS, CELL_W, CELL_H, GRID_Y = 11, 12, 16, 8, 24
PADDLE_Y, PADDLE_H, PADDLE_SPEED = 212, 6, 3.0
BALL_R = 2
SPEED_MIN, SPEED_MAX, SPEED_STEP, HITS_PER_STEP = 2.0, 4.5, 0.25, 10
MAX_FRAMES = 108_000
# Degrees from vertical for the six equal segments of the paddle.
BOUNCE = (-60, -45, -25, 25, 45, 60)

NOOP, FIRE, MOVE_RIGHT, MOVE_LEFT, RIGHT_FIRE, LEFT_FIRE = range(6)
ACTIONS = ("NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE")

BRICK_RGB = {
    "1": (240, 240, 240), "2": (240, 144, 32), "3": (64, 208, 240),
    "4": (64, 208, 48), "5": (224, 48, 32), "6": (48, 80, 240),
    "7": (240, 96, 208), "8": (240, 224, 48),
    "S": (152, 152, 160), "G": (184, 152, 16),
}  # fmt: skip
CAPSULE_RGB = {
    "S": (250, 120, 10), "C": (10, 250, 110), "L": (250, 10, 60),
    "E": (10, 90, 250), "D": (10, 230, 250), "B": (250, 10, 230),
    "P": (120, 120, 130),
}  # fmt: skip
CAPSULE_ODDS = {"S": 4, "C": 3, "L": 3, "E": 4, "D": 4, "B": 1, "P": 1}
PADDLE_RGB = {"": (200, 64, 64), "E": (200, 64, 64), "C": (64, 200, 64), "L": (64, 64, 200)}
WALL_RGB, ENEMY_RGB = (112, 112, 112), (150, 40, 180)
LASER_RGB, BALL_RGB = (250, 250, 100), (255, 255, 255)


@dataclass
class Ball:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    held: float | None = None  # offset from the paddle centre while held


class ArkanoidEnv:
    action_meanings = ACTIONS

    def __init__(self, stages: list[int] | None = None, max_frames: int = MAX_FRAMES):
        self._stages = list(range(len(LEVELS))) if stages is None else list(stages)
        self._max_frames = max_frames

    # ---- Gymnasium-style API -------------------------------------------------
    def reset(self, seed: int = 0) -> tuple[np.ndarray, dict]:
        self._rng = random.Random(seed)
        self._frame = self._score = self._cleared = 0
        self._lives = 3
        self._won = False
        self._load()
        return self._render(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        before = self._score
        self._frame += 1
        self._move_paddle(action)
        if action in (FIRE, RIGHT_FIRE, LEFT_FIRE):
            self._fire()
        self._move_lasers()
        self._move_enemies()
        self._move_capsule()
        for ball in list(self._balls):
            self._move_ball(ball)
        self._balls = [b for b in self._balls if b.y < HEIGHT + BALL_R]
        if self._warp or not self._left:
            self._next_stage()
        elif not self._balls:
            self._lives -= 1
            if self._lives:
                self._serve()
        done = self._won or self._lives == 0
        cut = not done and self._frame >= self._max_frames
        return self._render(), float(self._score - before), done, cut, self._info()

    def _info(self) -> dict:
        """Bookkeeping for the evaluator. Policies never receive it."""
        return {
            "score": self._score, "lives": self._lives, "cleared": self._cleared,
            "won": self._won, "frame": self._frame, "bricks": self._left,
        }  # fmt: skip

    # ---- stage flow ----------------------------------------------------------
    def _load(self) -> None:
        rows = LEVELS[self._stages[self._cleared]]
        self._grid = [list(r) for r in rows] + [["."] * COLS for _ in range(ROWS - len(rows))]
        self._armor = {
            (r, c): 2 for r in range(ROWS) for c in range(COLS) if self._grid[r][c] == "S"
        }
        self._left = sum(k not in ".G" for row in self._grid for k in row)
        canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        canvas[:TOP] = canvas[:, :LEFT] = canvas[:, RIGHT:] = WALL_RGB
        for r, row in enumerate(self._grid):
            for c, k in enumerate(row):
                if k != ".":
                    y, x = GRID_Y + r * CELL_H, LEFT + c * CELL_W
                    canvas[y : y + CELL_H - 1, x : x + CELL_W - 1] = BRICK_RGB[k]
        self._canvas = canvas
        self._serve()

    def _serve(self) -> None:
        self._power, self._px = "", (LEFT + RIGHT) / 2
        self._capsule: list | None = None
        self._lasers: list[list[float]] = []
        self._enemies: list[list[float]] = []
        self._cooldown = self._hits = self._hold = 0
        self._speed = SPEED_MIN
        self._warp = self._gate = False
        self._balls = [Ball(0, 0, held=self._rng.uniform(-12, 12))]
        self._carry()

    def _next_stage(self) -> None:
        self._cleared += 1
        if self._cleared == len(self._stages):
            self._won = True
        else:
            self._load()

    # ---- paddle, powers ------------------------------------------------------
    @property
    def _half(self) -> int:
        return 24 if self._power == "E" else 16

    def _move_paddle(self, action: int) -> None:
        d = {MOVE_RIGHT: 1, RIGHT_FIRE: 1, MOVE_LEFT: -1, LEFT_FIRE: -1}.get(action, 0)
        self._px += d * PADDLE_SPEED
        if self._gate and self._px >= RIGHT - self._half:
            self._warp = True
            self._score += 10_000
        self._px = min(RIGHT - self._half, max(LEFT + self._half, self._px))
        self._cooldown = max(0, self._cooldown - 1)
        if any(b.held is not None for b in self._balls):
            self._hold += 1
            self._carry()
            if self._hold >= 180:
                self._release()

    def _carry(self) -> None:
        for b in self._balls:
            if b.held is not None:
                b.x = min(RIGHT - BALL_R, max(LEFT + BALL_R, self._px + b.held))
                b.y = PADDLE_Y - BALL_R

    def _release(self) -> None:
        self._hold = 0
        for b in self._balls:
            if b.held is not None:
                b.held = None
                self._bounce(b)

    def _fire(self) -> None:
        if any(b.held is not None for b in self._balls):
            self._release()
        elif self._power == "L" and not self._cooldown and len(self._lasers) < 4:
            self._cooldown = 10
            self._lasers += [[self._px - 8, PADDLE_Y - 4], [self._px + 8, PADDLE_Y - 4]]

    def _bounce(self, b: Ball) -> None:
        part = int((b.x - self._px + self._half) / (2 * self._half) * 6)
        angle = math.radians(BOUNCE[min(5, max(0, part))])
        b.vx, b.vy = self._speed * math.sin(angle), -self._speed * math.cos(angle)

    def _collect(self, kind: str) -> None:
        self._score += 1000
        if kind in "CLE":
            if self._power == "C" and kind != "C":
                self._release()
            self._power = kind
            self._px = min(RIGHT - self._half, max(LEFT + self._half, self._px))
        elif kind == "S":
            self._hits = 0
            self._set_speed(SPEED_MIN)
        elif kind == "D":
            self._release()
            b = self._balls[0]
            for turn in (-0.3, 0.3):
                c, s = math.cos(turn), math.sin(turn)
                self._balls.append(Ball(b.x, b.y, c * b.vx - s * b.vy, s * b.vx + c * b.vy))
        elif kind == "B":
            self._gate = True
        else:
            self._lives += 1

    def _set_speed(self, speed: float) -> None:
        for b in self._balls:
            b.vx *= speed / self._speed
            b.vy *= speed / self._speed
        self._speed = speed

    # ---- moving things -------------------------------------------------------
    def _move_lasers(self) -> None:
        alive = []
        for x, y in self._lasers:
            y -= 6
            cell = self._cell(x, y)
            if cell:
                self._hit(*cell, drop=False)
            elif y > TOP and not self._hit_enemy(x, y, 1):
                alive.append([x, y])
        self._lasers = alive

    def _move_enemies(self) -> None:
        if len(self._enemies) < 3 and self._rng.random() < 1 / 500:
            self._enemies.append([self._rng.choice((48.0, 144.0)), 16.0, 0.5])
        alive = []
        for e in self._enemies:
            if self._rng.random() < 0.03:
                e[2] = self._rng.choice((-0.7, 0.7))
            e[0] = min(RIGHT - 6, max(LEFT + 6, e[0] + e[2]))
            e[1] += 0.35
            if abs(e[0] - self._px) < self._half + 6 and PADDLE_Y - 6 < e[1] < PADDLE_Y + 12:
                self._score += 100
            elif e[1] < HEIGHT + 6:
                alive.append(e)
        self._enemies = alive

    def _move_capsule(self) -> None:
        if self._capsule:
            x, y, kind = self._capsule
            self._capsule[1] = y = y + 1
            if abs(x - self._px) < self._half + 7 and PADDLE_Y - 4 < y < PADDLE_Y + 10:
                self._capsule = None
                self._collect(kind)
            elif y > HEIGHT + 4:
                self._capsule = None

    def _cell(self, x: float, y: float) -> tuple[int, int] | None:
        r, c = int((y - GRID_Y) // CELL_H), int((x - LEFT) // CELL_W)
        if 0 <= r < ROWS and 0 <= c < COLS and self._grid[r][c] != ".":
            return r, c
        return None

    def _hit_enemy(self, x: float, y: float, r: float) -> bool:
        for e in self._enemies:
            if abs(e[0] - x) < 6 + r and abs(e[1] - y) < 6 + r:
                self._enemies.remove(e)
                self._score += 100
                return True
        return False

    def _hit(self, r: int, c: int, drop: bool = True) -> None:
        kind = self._grid[r][c]
        if kind == "G":
            return
        if kind == "S":
            self._armor[r, c] -= 1
            if self._armor[r, c]:
                return
            self._score += 50 * (self._cleared + 1)
        else:
            self._score += 40 + 10 * int(kind)
        self._grid[r][c] = "."
        self._left -= 1
        y, x = GRID_Y + r * CELL_H, LEFT + c * CELL_W
        self._canvas[y : y + CELL_H, x : x + CELL_W] = 0
        roll = self._rng.random()
        if drop and kind != "S" and not self._capsule and len(self._balls) == 1 and roll < 0.15:
            pick = self._rng.choices(list(CAPSULE_ODDS), list(CAPSULE_ODDS.values()))[0]
            self._capsule = [x + 8.0, y + 4.0, pick]

    def _touch(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """Collide the two leading corners; the one nearer its cell centre wins."""
        cells = {cell: p for p in (a, b) if (cell := self._cell(*p))}
        if not cells:
            return False
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        self._hit(*(self._cell(*mid) or next(iter(cells))))
        return True

    def _move_ball(self, b: Ball) -> None:
        if b.held is not None:
            return
        n = math.ceil(self._speed)
        struck = False
        for _ in range(n):
            b.x += b.vx / n
            e = b.x + math.copysign(BALL_R, b.vx)
            if not LEFT <= e <= RIGHT or self._touch((e, b.y - 1.5), (e, b.y + 1.5)):
                struck |= LEFT <= e <= RIGHT
                b.x -= b.vx / n
                b.vx = -b.vx
            b.y += b.vy / n
            e = b.y + math.copysign(BALL_R, b.vy)
            if e < TOP or self._touch((b.x - 1.5, e), (b.x + 1.5, e)):
                struck = True
                b.y -= b.vy / n
                b.vy = -b.vy
            if self._hit_enemy(b.x, b.y, BALL_R):
                struck = True
                b.vy = -b.vy
            if (
                b.vy > 0
                and PADDLE_Y - BALL_R <= b.y <= PADDLE_Y + 2
                and abs(b.x - self._px) <= self._half + BALL_R
            ):
                b.y = PADDLE_Y - BALL_R
                struck = True
                if self._power == "C":
                    b.held, b.vx, b.vy = b.x - self._px, 0.0, 0.0
                else:
                    self._bounce(b)
                break
        if struck:
            self._hits += 1
            if self._hits % HITS_PER_STEP == 0 and self._speed < SPEED_MAX:
                self._set_speed(self._speed + SPEED_STEP)

    # ---- drawing -------------------------------------------------------------
    def _render(self) -> np.ndarray:
        img = self._canvas.copy()

        def box(x: float, y: float, hw: int, hh: int, rgb: tuple) -> None:
            x0, y0 = round(x) - hw, round(y) - hh
            img[max(0, y0) : max(0, y0 + 2 * hh), max(0, x0) : max(0, x0 + 2 * hw)] = rgb

        if self._gate:
            img[PADDLE_Y - 12 : PADDLE_Y + 12, RIGHT:] = CAPSULE_RGB["B"]
        for x, y, _ in self._enemies:
            box(x, y, 6, 6, ENEMY_RGB)
        if self._capsule:
            x, y, kind = self._capsule
            box(x, y, 7, 4, CAPSULE_RGB[kind])
        for x, y in self._lasers:
            box(x, y, 1, 3, LASER_RGB)
        box(self._px, PADDLE_Y + PADDLE_H / 2, self._half, PADDLE_H // 2, PADDLE_RGB[self._power])
        for b in self._balls:
            box(b.x, b.y, BALL_R, BALL_R, BALL_RGB)
        return img
