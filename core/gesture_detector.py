"""Gesture detection: pinch to change the filter.

Only one gesture is exposed — pinch (thumb tip touching index tip) —
because it is the one gesture that cannot interfere with forming the
frame: the frame itself keeps the thumb and index tips apart. Twisting
a hand can bring the two tips close in projection for a few frames, so
a pinch must be *held* (``settings.pinch_hold``) before it fires —
transient crossings are ignored. The original flick and crossed-hand
gestures were removed: flick fired on frame-to-frame wrist displacement
(jitter-prone, and triggered by the very hand motion used to position
the frame) and the crossed-hand detection only existed to label the
self-intersecting "bowtie" portal, which this app no longer uses.
"""

from __future__ import annotations

import time
from typing import List, Optional

from config.settings import Settings
from core.hand_tracker import (
    HandData,
    INDEX_TIP,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
)
from utils.geometry import euclidean_distance


def _lm_px(hand: HandData, idx: int, w: int, h: int) -> tuple:
    """Landmark in pixel coordinates (0, 0) on failure."""
    try:
        x, y = hand.landmarks[idx]
        return (x * w, y * h)
    except (IndexError, TypeError):
        return (0.0, 0.0)


class GestureDetector:
    """Detect a pinch and fire it once per pinch (rising edge + hold).

    The pinch must be *held* for ``settings.pinch_hold`` seconds before
    it fires: twisting a hand can bring the thumb and index tips close
    in projection for a few frames without an actual pinch, and those
    transients must not switch filters. A deliberate pinch is held far
    longer than the hold window. After firing, holding the pinch never
    re-fires it (rising edge), and the cooldown suppresses quick
    re-pinches.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pinching = False
        self._pinch_since = -1e9
        self._fired = False
        self._last_fire = -1e9

    def is_pinching(self, hand: HandData, w: int, h: int) -> bool:
        """True when thumb tip and index tip are close relative to palm size."""
        try:
            palm = euclidean_distance(
                _lm_px(hand, WRIST, w, h), _lm_px(hand, MIDDLE_MCP, w, h)
            )
            if palm < 1e-6:
                return False
            gap = euclidean_distance(
                _lm_px(hand, THUMB_TIP, w, h), _lm_px(hand, INDEX_TIP, w, h)
            )
            return gap < self.settings.pinch_ratio * palm
        except Exception:
            return False

    def update(
        self,
        hands: List[HandData],
        w: int,
        h: int,
        now: Optional[float] = None,
    ) -> bool:
        """Call once per frame. Returns True exactly once per pinch:
        when a pinch has been held for ``pinch_hold`` seconds and the
        cooldown has elapsed. Transient tip crossings (a few frames)
        never fire; holding the pinch never re-fires it."""
        now = time.perf_counter() if now is None else now
        active = any(self.is_pinching(hand, w, h) for hand in hands)

        fire = False
        if active:
            if not self._pinching:
                # Rising edge: start the hold clock.
                self._pinching = True
                self._pinch_since = now
                self._fired = False
            if (
                not self._fired
                and (now - self._pinch_since) >= self.settings.pinch_hold
                and (now - self._last_fire) >= self.settings.pinch_cooldown
            ):
                fire = True
                self._fired = True
                self._last_fire = now
        else:
            self._pinching = False
            self._fired = False
        return fire

    def reset(self) -> None:
        self._pinching = False
        self._pinch_since = -1e9
        self._fired = False
        self._last_fire = -1e9
