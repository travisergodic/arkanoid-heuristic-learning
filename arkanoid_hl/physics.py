"""The policy's own model of the ball, rebuilt from what the pixels show.

It never touches the game. When the two disagree, the tracker notices and replans.
"""

from __future__ import annotations

from math import ceil, cos, hypot, radians, sin

from .vision import CELL_H, COLS, EMPTY, GRID_Y, LEFT, RIGHT, SOFT, SOLID, TOP

BALL_R = 2
CONTACT_Y = 210.0  # ball centre when it rests on the paddle
X_LO, X_HI = LEFT + BALL_R, RIGHT - BALL_R
ANGLES = tuple(radians(a) for a in (-60, -45, -25, 25, 45, 60))
SPEEDS = tuple(2 + i / 4 for i in range(11))
# Undisturbed balls only ever fly at these velocities.
LATTICE = [
    (sx * s * sin(a), sy * s * cos(a))
    for s in SPEEDS for a in ANGLES[3:] for sx in (-1, 1) for sy in (-1, 1)
]  # fmt: skip


def reflect(x: float) -> float:
    span = X_HI - X_LO
    x = (x - X_LO) % (2 * span)
    return X_LO + min(x, 2 * span - x)


def launch(speed: float, segment: int) -> tuple[float, float]:
    return speed * sin(ANGLES[segment]), -speed * cos(ANGLES[segment])


def flatten(bricks) -> list[int]:
    """Lay the wall out on a 32x16 cell map so a lookup needs no bounds checks."""
    flat = [EMPTY] * 512
    for r, row in enumerate(bricks.tolist()):
        flat[(r + GRID_Y // CELL_H) << 4 : ((r + GRID_Y // CELL_H) << 4) + COLS] = row
    return flat


class Flight:
    """Result of a trace: where and when the ball comes back, and what it broke."""

    __slots__ = ("hits", "t", "wall", "x")

    def __init__(self, x: float, t: float, hits: list[float], wall: list[int]):
        self.x, self.t, self.hits, self.wall = x, t, hits, wall


def trace(x, y, vx, vy, wall: list[int], limit: float = 500.0) -> Flight:
    """Fly the ball through `wall` until it reaches the paddle line or `limit` frames pass."""
    wall = wall[:]
    floor = next((((i >> 4) + 1) * CELL_H for i in range(511, -1, -1) if wall[i]), 0) + 3
    hits: list[float] = []
    n = ceil(hypot(vx, vy))
    dx, dy, dt = vx / n, vy / n, 1 / n
    t = 0.0
    while t < limit:
        if y > floor:  # nothing but side walls down here: jump
            k = max(0.0, (CONTACT_Y - y) / dy if dy > 0 else (floor - y) / dy)
            far = x + dx * k
            if dy > 0:
                return Flight(reflect(far), t + k * dt, hits, wall)
            if (far - X_LO) // (X_HI - X_LO) % 2:
                dx = -dx
            x, y, t = reflect(far), y + dy * k, t + k * dt
        x += dx
        e = x + (BALL_R if dx > 0 else -BALL_R)
        if not LEFT <= e <= RIGHT:
            x -= dx
            dx = -dx
        else:
            c = (int(e) - LEFT) >> 4
            i, j = (int(y - 1.5) >> 3) << 4 | c, (int(y + 1.5) >> 3) << 4 | c
            if wall[i] or wall[j]:
                _strike(wall, i, j, (int(y) >> 3) << 4 | c, hits, t)
                x -= dx
                dx = -dx
        y += dy
        e = y + (BALL_R if dy > 0 else -BALL_R)
        if e < TOP:
            y -= dy
            dy = -dy
        else:
            r = (int(e) >> 3) << 4
            i, j = r | (int(x - 1.5) - LEFT) >> 4, r | (int(x + 1.5) - LEFT) >> 4
            if wall[i] or wall[j]:
                _strike(wall, i, j, r | (int(x) - LEFT) >> 4, hits, t)
                y -= dy
                dy = -dy
        t += dt
    return Flight(x, limit, hits, wall)


def _strike(wall: list[int], i: int, j: int, mid: int, hits: list[float], t: float) -> None:
    cell = mid if wall[mid] else i if wall[i] else j
    if wall[cell] != SOLID:
        hits.append(t)
        wall[cell] = EMPTY if wall[cell] == SOFT else SOFT


class Track:
    """One ball: a straight-line fit since its last bounce, snapped to the lattice."""

    def __init__(self, x: float, y: float):
        self.points = [(x, y)]
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
        self.flight: Flight | None = None
        self.shot: int | None = None
        self.snapped = False
        self.still = 0  # consecutive frames resting on the paddle

    @property
    def age(self) -> int:
        return len(self.points) - 1

    def gap(self, x: float, y: float) -> float:
        return hypot(self.x + self.vx - x, self.y + self.vy - y)

    def update(self, x: float, y: float) -> None:
        # Rounding moves a two-point velocity by up to 1px, so be lenient while young.
        if self.age and self.gap(x, y) > (1.3 if self.age >= 3 else 2.2):
            self.points = [(x, y)]
            self.x, self.y = x, y
            return
        self.points.append((x, y))
        n = self.age
        if self.snapped and n > 12:
            self.x, self.y = self.x + self.vx, self.y + self.vy
            return
        x0, y0 = self.points[0]
        vx, vy = (x - x0) / n, (y - y0) / n
        self.snapped = False
        if n >= 3:
            snap = min(LATTICE, key=lambda v: abs(v[0] - vx) + abs(v[1] - vy))
            if abs(snap[0] - vx) < 0.04 + 1 / n and abs(snap[1] - vy) < 0.04 + 1 / n:
                vx, vy = snap
                self.snapped = True
        # Average out pixel rounding along the whole segment.
        self.x = sum(p[0] - vx * i for i, p in enumerate(self.points)) / (n + 1) + vx * n
        self.y = sum(p[1] - vy * i for i, p in enumerate(self.points)) / (n + 1) + vy * n
        self.vx, self.vy = vx, vy
