"""What differs in the wkeeling game: how to track its ball and when to predict again.

Bounces come from the shared model in physics.py. A model of this game's whole-pixel
steps was tried and removed: it did not play measurably better (docs/iteration_notes.md).
"""

from __future__ import annotations

from .physics import Physics, Track


class PixelTrack(Track):
    """Positions are exact here and speed drifts, so the last step is the velocity."""

    def update(self, x: float, y: float) -> None:
        vx, vy = x - self.x, y - self.y
        turned = self.age and max(abs(vx - self.vx), abs(vy - self.vy)) > 1.1
        self.points = [(x, y)] if turned else [*self.points, (x, y)]
        self.x, self.y, self.vx, self.vy = x, y, vx, vy


class PixelPhysics(Physics):
    track = PixelTrack
    replan = (1, 4, *range(10, 500, 12))

    def due(self, age: int, wait: float) -> bool:
        """Bounces are partly random, so errors pile up: recheck every frame near the end."""
        return age in self.replan or (age > 0 and wait <= 30)

    def speed(self, vx: float, vy: float) -> float:
        return max(5.0, super().speed(vx, vy))  # a ball can stall for a frame
