"""The policy's own model of the ball, rebuilt from what the pixels show.

It never touches the game. When the two disagree, the tracker notices and replans.
"""

from __future__ import annotations

from math import ceil, cos, hypot, sin

from .world import EMPTY, SOFT, SOLID, World


class Flight:
    """Result of a trace: where and when the ball comes back, and what it broke."""

    __slots__ = ("hits", "t", "wall", "x")

    def __init__(self, x: float, t: float, hits: list[float], wall: list[int]):
        self.x, self.t, self.hits, self.wall = x, t, hits, wall


def _strike(wall: list[int], i: int, j: int, mid: int, hits: list[float], t: float) -> None:
    cell = mid if wall[mid] else i if wall[i] else j
    if wall[cell] != SOLID:
        hits.append(t)
        wall[cell] = EMPTY if wall[cell] == SOFT else SOFT


class Track:
    """One ball: a straight-line fit since its last bounce, snapped to the lattice."""

    def __init__(self, x: float, y: float, lattice: list[tuple[float, float]]):
        self.lattice = lattice
        self.points = [(x, y)]
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
        self.flight: Flight | None = None
        self.shot: int | None = None
        self.snapped = False
        self.still = 0  # consecutive frames resting on the paddle
        self.hidden = 0  # consecutive frames without a detection

    @property
    def age(self) -> int:
        return len(self.points) - 1

    def gap(self, x: float, y: float) -> float:
        return hypot(self.x + self.vx - x, self.y + self.vy - y)

    def coast(self) -> None:
        self.x, self.y, self.hidden = self.x + self.vx, self.y + self.vy, self.hidden + 1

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
        if n >= 3 and self.lattice:
            snap = min(self.lattice, key=lambda v: abs(v[0] - vx) + abs(v[1] - vy))
            if abs(snap[0] - vx) < 0.04 + 1 / n and abs(snap[1] - vy) < 0.04 + 1 / n:
                vx, vy = snap
                self.snapped = True
        # Average out pixel rounding along the whole segment.
        self.x = sum(p[0] - vx * i for i, p in enumerate(self.points)) / (n + 1) + vx * n
        self.y = sum(p[1] - vy * i for i, p in enumerate(self.points)) / (n + 1) + vy * n
        self.vx, self.vy = vx, vy


class Physics:
    track = Track
    replan = (3, 8, 24)  # frames after a bounce at which the fit has improved enough to replan

    def __init__(self, world: World):
        w = self.world = world
        self.x_lo, self.x_hi = w.left + w.ball_r, w.right - w.ball_r
        # Pixel -> cell tables with an empty border, so lookups need no bounds checks.
        self.stride = w.cols + 1
        self.row = [w.rows * self.stride] * 2000
        self.col = [w.cols] * 2000
        for r in range(w.rows):
            for y in range(w.grid_y + r * w.cell_h, w.grid_y + (r + 1) * w.cell_h):
                self.row[y] = r * self.stride
        for c in range(w.cols):
            for x in range(w.grid_x + c * w.cell_w, w.grid_x + (c + 1) * w.cell_w):
                self.col[x] = c
        # Undisturbed balls only ever fly at these velocities (empty: unknown).
        self.lattice = [
            (sx * s * sin(a), sy * s * cos(a))
            for s in w.speeds for a in w.angles if a > 0 for sx in (-1, 1) for sy in (-1, 1)
        ]  # fmt: skip

    def flatten(self, bricks) -> list[int]:
        flat: list[int] = []
        for row in bricks.tolist():
            flat += [*row, EMPTY]
        return flat + [EMPTY] * self.stride

    def reflect(self, x: float) -> float:
        span = self.x_hi - self.x_lo
        x = (x - self.x_lo) % (2 * span)
        return self.x_lo + min(x, 2 * span - x)

    def due(self, age: int, wait: float) -> bool:
        """Time to predict the landing again? This model is exact, so the fit alone decides."""
        return age in self.replan

    def speed(self, vx: float, vy: float) -> float:
        return (vx**2 + vy**2) ** 0.5

    def launch(self, speed: float, segment: int) -> tuple[float, float]:
        a = self.world.angles[segment]
        return speed * sin(a), -speed * cos(a)

    def trace(self, x, y, vx, vy, wall: list[int], limit: float = 500.0) -> Flight:
        """Fly the ball through `wall` until it reaches the paddle line or `limit` frames pass."""
        w, row, col = self.world, self.row, self.col
        left, right, top, radius, side = w.left, w.right, w.top, w.ball_r, w.ball_side
        wall = wall[:]
        last = next((i for i in range(len(wall) - 1, -1, -1) if wall[i]), -self.stride)
        floor = w.grid_y + w.cell_h * (last // self.stride + 1) + radius + 1
        hits: list[float] = []
        n = ceil(hypot(vx, vy))
        dx, dy, dt = vx / n, vy / n, 1 / n
        t = 0.0
        while t < limit:
            if y > floor:  # nothing but side walls down here: jump
                k = max(0.0, (w.contact_y - y) / dy if dy > 0 else (floor - y) / dy)
                far = x + dx * k
                if dy > 0:
                    return Flight(self.reflect(far), t + k * dt, hits, wall)
                if (far - self.x_lo) // (self.x_hi - self.x_lo) % 2:
                    dx = -dx
                x, y, t = self.reflect(far), y + dy * k, t + k * dt
            x += dx
            e = x + (radius if dx > 0 else -radius)
            if not left <= e <= right:
                x -= dx
                dx = -dx
            else:
                c = col[int(e)]
                i, j = row[int(y - side)] + c, row[int(y + side)] + c
                if wall[i] or wall[j]:
                    _strike(wall, i, j, row[int(y)] + c, hits, t)
                    x -= dx
                    dx = -dx
            y += dy
            e = y + (radius if dy > 0 else -radius)
            if e < top:
                y -= dy
                dy = -dy
            else:
                r = row[int(e)]
                i, j = r + col[int(x - side)], r + col[int(x + side)]
                if wall[i] or wall[j]:
                    _strike(wall, i, j, r + col[int(x)], hits, t)
                    y -= dy
                    dy = -dy
            t += dt
        return Flight(x, limit, hits, wall)
