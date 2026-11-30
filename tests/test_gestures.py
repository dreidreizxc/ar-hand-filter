"""Gesture detector tests: pinch detection is scale-invariant, fires
exactly once per pinch (after being *held*), respects the cooldown,
rejects the transient thumb/index crossings that happen while twisting
a hand, and — critically — the frame-forming pose (thumb and index
apart) never triggers it.
"""

from __future__ import annotations

import pathlib
import sys
from typing import List, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings  # noqa: E402
from core.gesture_detector import GestureDetector  # noqa: E402
from core.hand_tracker import HandData  # noqa: E402

Point = Tuple[float, float]

W, H = 1920, 1080  # the app's working resolution


def _hand(points: dict, handedness: str = "Right") -> HandData:
    """Build a 21-landmark hand; `points` overrides specific indices."""
    lms: List[Point] = [(0.5, 0.6)] * 21
    lms = list(lms)
    lms[0] = (0.5, 0.8)     # wrist
    lms[9] = (0.5, 0.55)    # middle MCP -> palm size
    for idx, pt in points.items():
        lms[idx] = pt
    return HandData(handedness=handedness, landmarks=lms)


def _pinching_hand(scale: float = 1.0, handedness: str = "Right") -> HandData:
    """Thumb tip touching index tip, scaled about the palm centre."""
    centre = (0.5, 0.65)
    raw = {
        4: (0.485, 0.56),   # thumb tip
        8: (0.495, 0.56),   # index tip -> ~19 px apart at 1920x1080
    }
    scaled = {
        k: (centre[0] + (v[0] - centre[0]) * scale,
            centre[1] + (v[1] - centre[1]) * scale)
        for k, v in raw.items()
    }
    return _hand(scaled, handedness)


def _open_hand(handedness: str = "Right") -> HandData:
    """Thumb and index far apart — the frame-forming pose."""
    return _hand({4: (0.35, 0.56), 8: (0.52, 0.35)}, handedness)


def run() -> int:
    failures = 0
    settings = get_settings()

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"  {detail}"))
        if not ok:
            failures += 1

    # --- detection basics ---
    g = GestureDetector(settings)
    check("pinch detected", g.is_pinching(_pinching_hand(), W, H))
    check(
        "pinch detected when scaled 2x (distance-invariant)",
        g.is_pinching(_pinching_hand(scale=2.0), W, H),
    )
    check(
        "pinch detected when scaled 0.5x",
        g.is_pinching(_pinching_hand(scale=0.5), W, H),
    )
    check("open hand is not a pinch", not g.is_pinching(_open_hand(), W, H))
    check(
        "frame pose never counts as a pinch",
        not g.is_pinching(_open_hand(), W, H),
    )

    # --- edge behaviour over a timeline (explicit clock) ---
    # pinch_hold = 0.12 s, pinch_cooldown = 0.6 s.
    g = GestureDetector(settings)
    open_h, pinch_h = _open_hand(), _pinching_hand()

    check("idle: no fire", not g.update([open_h], W, H, now=0.0))
    check(
        "pinch begins: hold clock starts, no fire yet",
        not g.update([pinch_h], W, H, now=0.10),
    )
    check(
        "still inside the hold window: no fire",
        not g.update([pinch_h], W, H, now=0.15),
    )
    check(
        "held past pinch_hold -> fires",
        g.update([pinch_h], W, H, now=0.23),
    )
    check("holding the pinch: no refire", not g.update([pinch_h], W, H, now=0.40))
    check("released", not g.update([open_h], W, H, now=0.50))
    check(
        "re-pinch: hold restarts, cooldown not yet met",
        not g.update([pinch_h], W, H, now=0.60)
        and not g.update([pinch_h], W, H, now=0.75),
    )
    check(
        "still held, cooldown elapsed -> fires",
        g.update([pinch_h], W, H, now=0.86),
    )
    check("released", not g.update([open_h], W, H, now=1.00))

    # --- transient tip crossing (a hand twisting) must NOT fire ---
    g = GestureDetector(settings)
    check("crossing frame 1: no fire", not g.update([pinch_h], W, H, now=2.00))
    check("crossing frame 2: no fire", not g.update([pinch_h], W, H, now=2.04))
    check("crossing ends: no fire", not g.update([open_h], W, H, now=2.08))
    check("still nothing afterwards", not g.update([open_h], W, H, now=2.50))
    # ...and a real pinch right after still works normally
    g.update([pinch_h], W, H, now=3.00)
    check("real pinch after a crossing fires", g.update([pinch_h], W, H, now=3.15))

    # --- both hands pinching simultaneously fires only once ---
    g = GestureDetector(settings)
    both = [_pinching_hand(handedness="Left"), _pinching_hand(handedness="Right")]
    first = g.update(both, W, H, now=5.0)
    second = g.update(both, W, H, now=5.15)
    third = g.update(both, W, H, now=5.4)
    check("two simultaneous pinches -> one fire", not first and second and not third)

    # --- one pinch among open hands still works ---
    g = GestureDetector(settings)
    mixed = [_open_hand(handedness="Left"), _pinching_hand(handedness="Right")]
    g.update(mixed, W, H, now=9.0)
    check("pinch with both hands visible fires", g.update(mixed, W, H, now=9.15))

    # --- reset clears state ---
    g = GestureDetector(settings)
    g.update([pinch_h], W, H, now=20.0)
    g.reset()
    check(
        "reset restarts the hold clock (no instant fire)",
        not g.update([pinch_h], W, H, now=20.1),
    )
    check(
        "reset allows a fresh pinch to fire",
        g.update([pinch_h], W, H, now=20.25),
    )

    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
