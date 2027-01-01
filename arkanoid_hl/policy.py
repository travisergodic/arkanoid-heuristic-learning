"""Arkanoid heuristic: policy(obs, step) -> action, from RGB pixels only."""

from __future__ import annotations

from dataclasses import dataclass

from .physics import CONTACT_Y, Track, flatten, launch, reflect, trace
from .vision import EMPTY, LEFT, RIGHT, SOLID, Scene, Vision

NOOP, FIRE, MOVE_RIGHT, MOVE_LEFT, RIGHT_FIRE, LEFT_FIRE = range(6)
PADDLE_SPEED = 3.0
CENTER = (LEFT + RIGHT) / 2
REPLAN = (3, 8, 24)  # frames after a bounce at which the fit has improved enough to replan


@dataclass(frozen=True)
class Config:
    track: bool = True  # model-based landing point; off = chase/intercept baselines
    intercept: bool = True
    aim: bool = True  # choose which paddle segment to hit with
    retry: float = 0.5  # cost of repeating a shot that broke nothing new
    guard: bool = True  # wait under the ball rather than at a far landing point
    loot: bool = True  # fetch capsules when there is time to get back
    laser: bool = True
    discount: float = 0.995
    margin: float = 8.0  # spare frames kept when leaving the landing point


VERSIONS: dict[str, dict] = {
    "chase": dict(track=False, intercept=False),
    "intercept": dict(track=False),
    "track": dict(aim=False, guard=False, loot=False, laser=False),
    "aim": dict(retry=0.0, guard=False, loot=False, laser=False),
    "retry": dict(guard=False, loot=False, laser=False),
    "guard": dict(loot=False, laser=False),
    "loot": dict(laser=False),
    "final": dict(),
}


class Policy:
    def __init__(self, version: str = "final", **overrides):
        self.cfg = Config(**{**VERSIONS[version], **overrides})
        self.reset()

    def reset(self) -> None:
        self._vision = Vision()
        self._tracks: list[Track] = []
        self._tried: dict[tuple[int, int], int] = {}
        self._left = -1
        self._prev: tuple[float, float] | None = None
        self._release: tuple[float, float] | None = None  # held offset, paddle x to fire from

    def __call__(self, obs, step: int) -> int:
        s = self._vision(obs)
        if not self.cfg.track:
            return self._baseline(s, step)
        left = int(((s.bricks != EMPTY) & (s.bricks != SOLID)).sum())
        if left != self._left:
            self._left = left
            self._tried.clear()
        self._wall = flatten(s.bricks)
        self._update_tracks(s)
        if s.gate:
            return self._steer(s, RIGHT)
        held = [t for t in self._tracks if t.still >= 2]
        if held:
            return FIRE if len(s.balls) > 1 else self._serve(s, held[0])
        self._release = None
        target, wait, ball_x = self._ball_goal(s)
        slack = wait - self.cfg.margin
        goal = target
        if self.cfg.guard:
            # An enemy can turn the ball at any time, so stay under it until we must go.
            goal = min(CENTER + 40, max(CENTER - 40, ball_x))
        if self.cfg.loot and s.capsule:
            _, x, y = s.capsule
            reach = s.half + 4
            spot = min(x + reach, max(x - reach, s.paddle))
            if abs(spot - s.paddle) <= PADDLE_SPEED * (CONTACT_Y + 8 - y):
                goal = spot
        reach = PADDLE_SPEED * max(0.0, slack)
        target = min(target + reach, max(target - reach, goal))
        fire = self.cfg.laser and s.power == "L" and self._above(s)
        return self._steer(s, target, fire)

    # ---- perception over time -----------------------------------------------
    def _update_tracks(self, s: Scene) -> None:
        free, kept = list(s.balls), []
        for t in self._tracks:
            if free:
                b = min(free, key=lambda p: t.gap(*p))
                if t.gap(*b) < 9:
                    free.remove(b)
                    rests = b[1] == CONTACT_Y and abs(b[0] - s.paddle) <= s.half + 2
                    t.still = t.still + 1 if rests and t.points[-1][1] == CONTACT_Y else 0
                    t.update(*b)
                    kept.append(t)
        self._tracks = kept + [Track(*b) for b in free]

    # ---- where the paddle must be ---------------------------------------------
    def _ball_goal(self, s: Scene) -> tuple[float, float, float]:
        """Paddle x for the next ball to land, frames left until then, and the ball's x now."""
        best = None
        for t in self._tracks:
            if t.y > CONTACT_Y + 1:
                continue
            if t.age == 0:
                t.shot = None
            replan = t.age in REPLAN or t.flight is None
            if t.flight:
                t.flight.t -= 1
            if replan and t.age >= 3 and abs(t.vy) > 0.1:
                t.flight = trace(t.x, t.y, t.vx, t.vy, self._wall)
            x, wait = (t.flight.x, t.flight.t) if t.flight else (t.x, 40.0)
            if best is None or wait < best[1]:
                best = x, wait, t
        if best is None:
            return s.paddle, 999.0, CENTER
        x, wait, t = best
        if not self.cfg.aim or t.flight is None or t.age < 3:
            return x, wait, t.x
        if t.shot is None or t.age in REPLAN:
            t.shot = self._choose(s, t)
        return x - self._offset(t.shot, s.half), wait, t.x

    @staticmethod
    def _offset(segment: int, half: float) -> float:
        return ((segment + 0.5) / 3 - 1) * half

    def _choose(self, s: Scene, t: Track) -> int:
        """Try all six returns in the model and keep the most useful reachable one."""
        speed = (t.vx**2 + t.vy**2) ** 0.5
        x, best = t.flight.x, (-1e9, 2)
        for k in range(6):
            goal = x - self._offset(k, s.half)
            over = max(LEFT + s.half - goal, goal - RIGHT + s.half, 0.0)
            late = max(0.0, abs(goal - s.paddle) / PADDLE_SPEED + 1 - t.flight.t)
            value = self._value(x, k, speed, t.flight.wall) - 10 * (over > 1.5) - over - late
            best = max(best, (value, k))
        return best[1]

    def _value(self, x: float, k: int, speed: float, wall) -> float:
        out = trace(x, CONTACT_Y - 1, *launch(speed, k), wall)
        gain = sum(self.cfg.discount**h for h in out.hits)
        return gain - self.cfg.retry * self._tried.get((round(x / 4), k), 0)

    # ---- held balls --------------------------------------------------------------
    def _serve(self, s: Scene, ball: Track) -> int:
        """A held ball leaves at the angle of its segment, so pick where to release it."""
        offset = ball.points[-1][0] - s.paddle
        if self._release is None or abs(self._release[0] - offset) > 2:
            k = min(5, max(0, int((offset + s.half) / (2 * s.half) * 6)))
            spots = [s.paddle]
            if self.cfg.aim:
                spots += [LEFT + s.half + 6 * i for i in range(int((RIGHT - LEFT - 2 * s.half) / 6) + 1)]
            best = max(spots, key=lambda p: self._value(p + offset, k, 2.5, self._wall))
            self._release = offset, best
        if abs(self._release[1] - s.paddle) <= 1.5:
            return FIRE
        return self._steer(s, self._release[1])

    # ---- acting --------------------------------------------------------------------
    def _above(self, s: Scene) -> bool:
        """Is the first brick over either gun breakable?"""
        for gun in (-8, 8):
            c = int((s.paddle + gun - LEFT) // 16)
            column = [k for k in s.bricks[:, c] if k != EMPTY]
            if column and column[-1] != SOLID:
                return True
        return False

    def _steer(self, s: Scene, target: float, fire: bool = False) -> int:
        error = min(RIGHT - s.half, max(LEFT + s.half, target)) - s.paddle
        if abs(error) <= PADDLE_SPEED / 2:
            return FIRE if fire else NOOP
        if error > 0:
            return RIGHT_FIRE if fire else MOVE_RIGHT
        return LEFT_FIRE if fire else MOVE_LEFT

    def _baseline(self, s: Scene, step: int) -> int:
        """First attempts, kept for comparison: follow the ball, or its straight-line landing."""
        if not s.balls:
            return NOOP
        x, y = max(s.balls, key=lambda b: b[1])
        target = x
        if self.cfg.intercept and self._prev:
            vx, vy = x - self._prev[0], y - self._prev[1]
            if vy > 0 and y < CONTACT_Y:
                target = reflect(x + vx * (CONTACT_Y - y) / vy)
        self._prev = x, y
        return self._steer(s, target, step % 2 == 0)
