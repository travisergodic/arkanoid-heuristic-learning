"""What a policy knows about a game: geometry and how the ball leaves the paddle.

These numbers come from looking at frames, never from a running game object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import radians

import numpy as np

EMPTY, SOFT, HARD, SOLID = 0, 1, 2, 3  # one hit, several hits, unbreakable


@dataclass
class Scene:
    """One decoded frame, in pixels of that game."""

    bricks: np.ndarray
    balls: list[tuple[float, float]] = field(default_factory=list)
    paddle: float = 0.0
    half: float = 0.0
    power: str = ""  # "L" while lasers are armed
    capsule: tuple[str, float, float] | None = None
    enemies: list[tuple[float, float]] = field(default_factory=list)
    gate: bool = False


@dataclass(frozen=True)
class World:
    left: int
    right: int
    top: int
    grid_x: int
    grid_y: int
    cell_w: int
    cell_h: int
    cols: int
    rows: int
    ball_r: float
    ball_side: float  # half-width of the edge that strikes a brick
    contact_y: float  # ball centre when it rests on the paddle
    paddle_speed: float
    aim_shift: float  # the segments sit this far right of even sixths
    bounce: tuple[float, ...]  # degrees from vertical, one per equal paddle segment
    speeds: tuple[float, ...]  # exact ball speeds, empty when they vary continuously
    serve_speed: float
    guns: float  # distance of each laser from the paddle centre
    pulse: bool  # fire acts when the button is let go
    match: float  # largest jump of one ball between frames
    coast: int  # frames to keep following a ball that something hides
    capsule_reach: float  # how far past the paddle's end a capsule is still caught
    unwanted: str  # capsules not worth fetching
    guard: float  # how far from the centre to wait

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple(radians(a) for a in self.bounce)


HOUSE = World(
    left=8, right=184, top=8, grid_x=8, grid_y=24, cell_w=16, cell_h=8, cols=11, rows=12,
    ball_r=2, ball_side=1.5, contact_y=210, paddle_speed=3, aim_shift=0,
    bounce=(-60, -45, -25, 25, 45, 60), speeds=tuple(2 + i / 4 for i in range(11)), serve_speed=2.5,
    guns=8, pulse=False, match=9, coast=0, capsule_reach=4, unwanted="", guard=40,
)  # fmt: skip
