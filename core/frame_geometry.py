"""Two-hand frame geometry: corner extraction, smoothing and quad ordering.

The frame is the quadrilateral whose corners are the thumb tip and the
index tip of each hand — the same four points the TikTok-style reference
uses for its hand-held window.

Design notes:

* MediaPipe returns hands in an arbitrary order that can change between
  frames. Raw tips are therefore matched to persistent *slots* by
  centroid proximity (optimal pairing for two hands), so temporal
  smoothing never mixes two hands together.
* Corners are smoothed with a time-corrected exponential filter, which
  removes landmark jitter without adding lag that scales with frame rate.
* The polygon boundary is a FIXED cycle over the slots —
  thumb0 -> index0 -> index1 -> thumb1 — never recomputed from the point
  geometry. That is what makes the frame twistable: rotate one hand's
  tips relative to the other and the outline deforms continuously with
  them, crossing itself into a two-lobe bowtie ("two diamonds") past
  ~90 degrees instead of being locked into one convex loop. The cycle
  cannot snap because it never depends on the points' positions — it is
  a plain permutation of smoothed values. Geometry-driven orderings are
  worse in both directions: angular sorting snaps the moment two corners
  line up with the centroid mid-twist, and a convex hull refuses the
  twist entirely. When both hands hold the same orientation (either hand
  in either slot) the cycle is a simple rectangle.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

from config.settings import Settings
from core.hand_tracker import HandData, INDEX_TIP, THUMB_TIP

# Normalised image coordinates, [0..1] on both axes.
Point = Tuple[float, float]


def order_frame_corners(pts: Sequence[Point]) -> List[Point]:
    """Order the four smoothed corners into the frame boundary.

    *pts* arrives as ``[slot0.thumb, slot0.index, slot1.thumb,
    slot1.index]`` (see ``FrameSmoother.quad``). The boundary traces one
    hand and then the other back — thumb0 -> index0 -> index1 -> thumb1.

    The order is a fixed permutation that never looks at the point
    positions, so it is continuous for any motion (nothing can snap) and
    it lets the outline follow a twist all the way into a self-
    intersecting two-lobe bowtie. With both hands oriented the same way
    — either hand in either slot — the result is a plain rectangle.
    """
    if len(pts) != 4:
        return list(pts)
    t0, i0, t1, i1 = pts
    return [t0, i0, i1, t1]


def _safe(hand: HandData, idx: int) -> Point:
    """Safely read a landmark, falling back to the image centre."""
    try:
        return hand.landmarks[idx]
    except (IndexError, TypeError):
        return (0.5, 0.5)


def _centroid(hand: HandData) -> Point:
    """Average of all landmarks — a stable "hand position" proxy."""
    lms = hand.landmarks
    if not lms:
        return (0.5, 0.5)
    n = len(lms)
    return (sum(p[0] for p in lms) / n, sum(p[1] for p in lms) / n)


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ema(prev: Point, new: Point, alpha: float) -> Point:
    return (
        prev[0] + (new[0] - prev[0]) * alpha,
        prev[1] + (new[1] - prev[1]) * alpha,
    )


class _HandSlot:
    """Smoothed thumb/index corners for one physical hand."""

    __slots__ = ("thumb", "index", "cx", "cy", "initialised", "last_seen")

    def __init__(self) -> None:
        self.thumb: Point = (0.5, 0.5)
        self.index: Point = (0.5, 0.5)
        self.cx: float = 0.5
        self.cy: float = 0.5
        self.initialised: bool = False
        self.last_seen: float = -1e9

    def feed(self, hand: HandData, now: float, alpha: float) -> None:
        thumb = _safe(hand, THUMB_TIP)
        index = _safe(hand, INDEX_TIP)
        cx, cy = _centroid(hand)
        if not self.initialised:
            self.thumb, self.index = thumb, index
            self.cx, self.cy = cx, cy
            self.initialised = True
        else:
            self.thumb = _ema(self.thumb, thumb, alpha)
            self.index = _ema(self.index, index, alpha)
            self.cx += (cx - self.cx) * alpha
            self.cy += (cy - self.cy) * alpha
        self.last_seen = now


class FrameSmoother:
    """Turns raw per-frame hand landmarks into a stable, ordered quad."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.slots: List[_HandSlot] = [_HandSlot(), _HandSlot()]
        self._last_t: Optional[float] = None

    def reset(self) -> None:
        self.slots = [_HandSlot(), _HandSlot()]
        self._last_t = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _step_alpha(self, now: float) -> float:
        if self._last_t is None:
            dt = 1.0 / 30.0
        else:
            dt = min(max(now - self._last_t, 1e-4), 0.1)
        self._last_t = now
        tau = max(self.settings.smooth_tau, 1e-3)
        return 1.0 - math.exp(-dt / tau)

    @staticmethod
    def _assign(
        hands: Sequence[HandData], slots: List[_HandSlot]
    ) -> List[Tuple[int, int]]:
        """Match hands (indices) to slots (indices).

        Free slots are claimed first (deterministically: leftmost hand
        gets the first free slot); once both slots exist the pairing
        with the smaller total centroid travel wins, so hands keep their
        smoothing state even if MediaPipe reorders or swaps labels.
        """
        cents = [_centroid(h) for h in hands]
        free = [i for i, s in enumerate(slots) if not s.initialised]
        pairs: List[Tuple[int, int]] = []

        if len(hands) == 1:
            if free:
                slot = free[0]
            else:
                slot = (
                    0
                    if _dist(cents[0], (slots[0].cx, slots[0].cy))
                    <= _dist(cents[0], (slots[1].cx, slots[1].cy))
                    else 1
                )
            pairs.append((0, slot))

        elif len(hands) >= 2:
            order = sorted(range(len(hands)), key=lambda k: cents[k][0])
            if len(free) >= 2:
                pairs = [(order[0], free[0]), (order[1], free[1])]
            elif len(free) == 1:
                f = free[0]
                h_near = min(
                    order[:2],
                    key=lambda k: _dist(cents[k], (slots[f].cx, slots[f].cy)),
                )
                h_far = order[1] if h_near == order[0] else order[0]
                pairs = [(h_near, f), (h_far, 1 - f)]
            else:
                d00 = _dist(cents[order[0]], (slots[0].cx, slots[0].cy)) + _dist(
                    cents[order[1]], (slots[1].cx, slots[1].cy)
                )
                d01 = _dist(cents[order[0]], (slots[1].cx, slots[1].cy)) + _dist(
                    cents[order[1]], (slots[0].cx, slots[0].cy)
                )
                pairs = (
                    [(order[0], 0), (order[1], 1)]
                    if d00 <= d01
                    else [(order[0], 1), (order[1], 0)]
                )
        return pairs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self, hands: Sequence[HandData], now: Optional[float] = None
    ) -> Optional[List[Point]]:
        """Feed this frame's hands and return the smoothed quad (normalised
        coordinates, ordered), or None when no stable two-hand frame
        exists yet."""
        now = time.perf_counter() if now is None else now
        alpha = self._step_alpha(now)
        for hand_idx, slot_idx in self._assign(hands, self.slots):
            if 0 <= hand_idx < len(hands):
                self.slots[slot_idx].feed(hands[hand_idx], now, alpha)
        return self.quad(now)

    def quad(self, now: Optional[float] = None) -> Optional[List[Point]]:
        """The current frame quad, or None.

        Both slots must have seen a hand within the grace window; the
        four smoothed corners are expanded slightly and ordered as the
        fixed slot cycle (thumb0 -> index0 -> index1 -> thumb1), so the
        outline follows a hand twist continuously — including into a
        crossed two-lobe shape — instead of snapping.
        """
        now = time.perf_counter() if now is None else now
        grace = self.settings.hand_grace_ms / 1000.0
        if not all(
            slot.initialised and (now - slot.last_seen) <= grace
            for slot in self.slots
        ):
            return None

        pts: List[Point] = []
        for slot in self.slots:
            pts.append(slot.thumb)
            pts.append(slot.index)

        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        f = self.settings.frame_expand
        pts = [(cx + (x - cx) * f, cy + (y - cy) * f) for x, y in pts]

        return order_frame_corners(pts)
