"""Arkanoid heuristic: policy(obs, step) -> action, from RGB pixels only."""

from __future__ import annotations

from dataclasses import dataclass

from .physics import Track
from .vision import Vision
from .world import EMPTY, SOLID, Scene

NOOP, FIRE, MOVE_RIGHT, MOVE_LEFT, RIGHT_FIRE, LEFT_FIRE = range(6)
RELEASED = {FIRE: NOOP, RIGHT_FIRE: MOVE_RIGHT, LEFT_FIRE: MOVE_LEFT}  # same move, button up


@dataclass(frozen=True)
class Config:
    track: bool = True  # model-based landing point; off = chase/intercept baselines
    intercept: bool = True
    aim: bool = True  # choose which paddle segment to hit with
    guard: bool = True  # wait under the ball rather than at a far landing point
    loot: bool = True  # fetch capsules when there is time to get back
    laser: bool = True
    discount: float = 0.995
    margin: float = 8.0  # spare frames kept when leaving the landing point


VERSIONS: dict[str, dict] = {
    "chase": dict(track=False, intercept=False),
    "intercept": dict(track=False),
    "track": dict(aim=False, guard=False, loot=False, laser=False),
    "aim": dict(guard=False, loot=False, laser=False),
    "guard": dict(loot=False, laser=False),
    "loot": dict(laser=False),
    "final": dict(),
}


class Policy:
    def __init__(self, version: str = "final", vision=Vision, **overrides):
        self._eye = vision
        self.world = vision.world
        self._physics = vision.physics(self.world)
        self._center = (self.world.left + self.world.right) / 2
        self.cfg = Config(**{**VERSIONS[version], **overrides})
        self._skip = [*self.world.unwanted]
        self.reset()

    def reset(self) -> None:
        self._vision = self._eye()
        self._tracks: list[Track] = []
        self._prev: tuple[float, float] | None = None
        self._fired = False
        self._pace = self.world.paddle_speed
        self._seen = (0.0, 0.0)  # paddle x and its last move
        self._release: tuple[float, float] | None = None  # held offset, paddle x to fire from

    def __call__(self, obs, step: int) -> int:
        action = self._act(self._vision(obs), step)
        if self.world.pulse and self._fired:
            action = RELEASED.get(action, action)
        self._fired = action in RELEASED
        return action

    def _act(self, s: Scene, step: int) -> int:
        if not self.cfg.track:
            return self._baseline(s, step)
        self._measure_pace(s.paddle)
        self._wall = self._physics.flatten(s.bricks)
        self._update_tracks(s)
        held = [t for t in self._tracks if t.still >= 2]
        if held:
            return FIRE if len(s.balls) > 1 else self._serve(s, held[0])
        self._release = None
        target, wait, ball_x = self._ball_goal(s)
        if s.gate and (self.world.right - s.half - s.paddle) / self._pace + 1 < wait:
            return MOVE_RIGHT  # push into the wall; stopping within the deadband misses the gate
        slack = wait - self.cfg.margin
        goal = target
        if self.cfg.guard:
            # An enemy can turn the ball at any time, so stay under it until we must go.
            goal = min(self._center + self.world.guard, max(self._center - self.world.guard, ball_x))
        if self.cfg.loot and s.capsule and s.capsule[0] not in self._skip:
            _, x, y = s.capsule
            reach = s.half + self.world.capsule_reach
            spot = min(x + reach, max(x - reach, s.paddle))
            if abs(spot - s.paddle) <= self._pace * (self.world.contact_y + 8 - y):
                goal = spot
        reach = self._pace * max(0.0, slack)
        target = min(target + reach, max(target - reach, goal))
        fire = self.cfg.laser and s.power == "L" and self._above(s)
        return self._steer(s, target, fire)

    # ---- perception over time -----------------------------------------------
    def _measure_pace(self, x: float) -> None:
        """The same move twice is the paddle's real speed; it changes between stages."""
        move = x - self._seen[0]
        if move == self._seen[1] and 0.5 < abs(move) / self.world.paddle_speed < 2:
            self._pace = abs(move)
        self._seen = x, move

    def _update_tracks(self, s: Scene) -> None:
        free, kept = list(s.balls), []
        for t in self._tracks:
            if free:
                b = min(free, key=lambda p: t.gap(*p))
                if t.gap(*b) < self.world.match:
                    free.remove(b)
                    rests = b[1] == self.world.contact_y and abs(b[0] - s.paddle) <= s.half + self.world.ball_r
                    t.still = t.still + 1 if rests and t.points[-1][1] == self.world.contact_y else 0
                    t.update(*b)
                    t.hidden = 0
                    kept.append(t)
                    continue
            if t.age and t.hidden < self.world.coast:  # something may be drawn over the ball
                t.coast()
                kept.append(t)
        self._tracks = kept + [self._physics.track(*b, self._physics.lattice) for b in free]

    # ---- where the paddle must be ---------------------------------------------
    def _ball_goal(self, s: Scene) -> tuple[float, float, float]:
        """Paddle x for the next ball to land, frames left until then, and the ball's x now."""
        best = None
        for t in self._tracks:
            if t.y > self.world.contact_y + 1:
                continue
            if t.age == 0:
                t.shot = None
            replan = t.flight is None or self._physics.due(t.age, t.flight.t)
            if t.flight:
                t.flight.t -= 1
            if replan and t.age >= self._physics.replan[0] and abs(t.vy) > 0.1:
                t.flight = self._physics.trace(t.x, t.y, t.vx, t.vy, self._wall)
            x, wait = (t.flight.x, t.flight.t) if t.flight else (t.x, 40.0)
            if best is None or wait < best[1]:
                best = x, wait, t
        if best is None:
            return s.paddle, 999.0, self._center
        x, wait, t = best
        if not self.cfg.aim or t.flight is None or t.age < self._physics.replan[0]:
            return x, wait, t.x
        if t.shot is None or t.age in self._physics.replan:
            t.shot = self._choose(s, t)
        return x - self._offset(t.shot, s.half), wait, t.x

    def _offset(self, segment: int, half: float) -> float:
        return ((segment + 0.5) / 3 - 1) * half + self.world.aim_shift

    def _choose(self, s: Scene, t: Track) -> int:
        """Try all six returns in the model and keep the most useful reachable one."""
        speed = self._physics.speed(t.vx, t.vy)
        x, best = t.flight.x, (-1e9, 2)
        for k in range(6):
            goal = x - self._offset(k, s.half)
            over = max(self.world.left + s.half - goal, goal - self.world.right + s.half, 0.0)
            late = max(0.0, abs(goal - s.paddle) / self._pace + 1 - t.flight.t)
            value = self._value(x, k, speed, t.flight.wall) - 10 * (over > 1.5) - over - late
            best = max(best, (value, k))
        return best[1]

    def _value(self, x: float, k: int, speed: float, wall) -> float:
        out = self._physics.trace(x, self.world.contact_y - 1, *self._physics.launch(speed, k), wall)
        return sum(self.cfg.discount**h for h in out.hits)

    # ---- held balls --------------------------------------------------------------
    def _serve(self, s: Scene, ball: Track) -> int:
        """A held ball leaves at the angle of its segment, so pick where to release it."""
        offset = ball.points[-1][0] - s.paddle
        if self._release is None or abs(self._release[0] - offset) > 2:
            k = min(5, max(0, int((offset - self.world.aim_shift + s.half) / (2 * s.half) * 6)))
            spots = [s.paddle]
            if self.cfg.aim:
                step = 2 * self._pace
                room = self.world.right - self.world.left - 2 * s.half
                spots += [self.world.left + s.half + step * i for i in range(int(room / step) + 1)]
            best = max(spots, key=lambda p: self._value(p + offset, k, self.world.serve_speed, self._wall))
            self._release = offset, best
        if abs(self._release[1] - s.paddle) <= self._pace / 2:
            return FIRE
        return self._steer(s, self._release[1])

    # ---- acting --------------------------------------------------------------------
    def _above(self, s: Scene) -> bool:
        """Is the first brick over either gun breakable?"""
        for gun in (-self.world.guns, self.world.guns):
            c = int((s.paddle + gun - self.world.grid_x) // self.world.cell_w)
            column = [k for k in s.bricks[:, c] if k != EMPTY]
            if column and column[-1] != SOLID:
                return True
        return False

    def _steer(self, s: Scene, target: float, fire: bool = False) -> int:
        error = min(self.world.right - s.half, max(self.world.left + s.half, target)) - s.paddle
        if abs(error) <= self._pace / 2:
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
            if vy > 0 and y < self.world.contact_y:
                target = self._physics.reflect(x + vx * (self.world.contact_y - y) / vy)
        self._prev = x, y
        return self._steer(s, target, step % 2 == 0)
