"""Real-time FPS counter."""

from __future__ import annotations

import time
from collections import deque


class FPSCounter:
    """Compute rolling FPS using a windowed average."""

    def __init__(self, window: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)
        self._fps: float = 0.0

    def tick(self) -> None:
        """Call once per frame."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 0:
                self._fps = (len(self._timestamps) - 1) / elapsed

    @property
    def fps(self) -> float:
        return round(self._fps, 1)
