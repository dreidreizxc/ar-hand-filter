"""PortalProcessor stability tests: the rendered frame must not blink
out when the tracked quad momentarily fails the size checks (a hand
twisted edge-on projects to a thin sliver), must never resurrect after
the hands are gone, and must recover cleanly when the hands return.
"""

from __future__ import annotations

import pathlib
import sys
from typing import List, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from config.settings import get_settings  # noqa: E402
from core.hand_tracker import HandData  # noqa: E402
from core.portal_processor import PortalProcessor  # noqa: E402
from filters.filter_bank import FilterBank  # noqa: E402

Point = Tuple[float, float]


def _hand(
    cx: float,
    cy: float,
    thumb: Point,
    index: Point,
    handedness: str = "Left",
) -> HandData:
    lms: List[Point] = [(cx, cy)] * 21
    lms = list(lms)
    lms[0] = (cx, cy + 0.10)
    lms[4] = thumb
    lms[8] = index
    lms[9] = (cx, cy)
    return HandData(handedness=handedness, landmarks=lms)


def _rect_hands() -> List[HandData]:
    """A good, large two-hand frame (well above min_frame_area)."""
    return [
        _hand(0.28, 0.50, (0.25, 0.65), (0.25, 0.35), "Left"),
        _hand(0.72, 0.50, (0.75, 0.65), (0.75, 0.35), "Right"),
    ]


def _sliver_hands() -> List[HandData]:
    """All four tips nearly collinear: the projected quad is a thin
    sliver whose area/bbox fall below the renderer's size culls —
    exactly what a hand twisted edge-on produces."""
    return [
        _hand(0.32, 0.55, (0.30, 0.5000), (0.35, 0.5005), "Left"),
        _hand(0.68, 0.45, (0.65, 0.4995), (0.70, 0.5000), "Right"),
    ]


def run() -> int:
    failures = 0
    settings = get_settings()
    bank = FilterBank()

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"  {detail}"))
        if not ok:
            failures += 1

    portal = PortalProcessor(settings, bank)
    frame = np.full(
        (settings.frame_height, settings.frame_width, 3), 120, dtype=np.uint8
    )
    clock = [1000.0]

    def feed(hands: List[HandData]) -> bool:
        clock[0] += 1 / 30
        return portal.render(frame, hands, bank.current_name, now=clock[0])

    # --- 1. A good rectangular frame renders directly ---
    warm = [feed(_rect_hands()) for _ in range(15)]
    check("rect frame renders", all(warm), f"{sum(warm)}/{len(warm)}")

    # --- 2. Twist into an edge-on sliver: the bridge keeps it visible ---
    # (EMA converges the corners toward the sliver over these frames;
    # once the size culls trip, the last good quad is held.)
    early = [feed(_sliver_hands()) for _ in range(15)]
    check(
        "sliver phase stays visible (bridged, no blink-out)",
        all(early),
        f"{sum(early)}/{len(early)}",
    )

    # --- 3. Still degenerate past degenerate_grace_ms: gives up ---
    late = [feed(_sliver_hands()) for _ in range(25)]
    check(
        "bridge expires after degenerate_grace_ms",
        any(late[:10]) and not any(late[-5:]),
        f"early={sum(late[:10])}/10 late={sum(late[-5:])}/5",
    )

    # --- 4. Hands actually leave: frame gone, no resurrection ---
    gone = [feed([]) for _ in range(20)]
    check("hands gone -> frame gone (stays gone)", not any(gone))

    # --- 5. Hands return: frame recovers ---
    back = [feed(_rect_hands()) for _ in range(5)]
    check("hands return -> frame recovers", all(back), f"{sum(back)}/{len(back)}")

    # --- 6. Twisted hand: the outline crosses into two lobes and both
    # are filtered (the "two diamonds" look), outline is thin white ---
    portal2 = PortalProcessor(settings, bank)
    raw_frame = np.full(
        (settings.frame_height, settings.frame_width, 3), 120, dtype=np.uint8
    )
    clock2 = [2000.0]

    def feed2(hands: List[HandData]) -> bool:
        clock2[0] += 1 / 30
        # Black & White is deterministic on this flat scene (120 -> 140),
        # so "line vs feed vs filter" can be told apart by brightness.
        return portal2.render(raw_frame, hands, "Black & White", now=clock2[0])

    bow = [_hand(0.28, 0.50, (0.25, 0.35), (0.25, 0.65), "Left"),
           _hand(0.72, 0.50, (0.75, 0.65), (0.75, 0.35), "Right")]
    # Single render: the slots initialise straight from the raw tips, and
    # a fresh buffer means the filter sees the unfiltered scene exactly
    # once (the live app re-reads the camera every frame; re-rendering
    # into the same buffer would compound the filter).
    ok = feed2(bow)
    check("twisted (crossed) frame renders", ok)
    shot = raw_frame.copy()

    # Sample the interior of each lobe (left triangle ~ (0.32, 0.5),
    # right triangle ~ (0.68, 0.5)) and the empty band above both
    # (top middle, y = 0.15 is outside the quad's y range entirely).
    h, w = settings.frame_height, settings.frame_width
    inside_a = shot[int(0.50 * h), int(0.32 * w)]
    inside_b = shot[int(0.50 * h), int(0.68 * w)]
    outside = shot[int(0.15 * h), int(0.50 * w)]
    check(
        "left lobe is filtered",
        tuple(inside_a) != (120, 120, 120),
        f"pixel={tuple(inside_a)}",
    )
    check(
        "right lobe is filtered",
        tuple(inside_b) != (120, 120, 120),
        f"pixel={tuple(inside_b)}",
    )
    check(
        "gap between lobes untouched",
        tuple(outside) == (120, 120, 120),
        f"pixel={tuple(outside)}",
    )

    # Outline: a thin white line on the left edge (x = 0.23 * w). The
    # scene is flat, so with Black & White every pixel in the band is
    # either raw feed (120) or filter output (140) — only the line
    # itself rises above 160.
    edge_x = int(0.23 * w)
    band = shot[int(0.50 * h), edge_x - 8 : edge_x + 4]
    brightness = band.max(axis=1)  # per-pixel brightest channel
    lit = int((brightness > 160).sum())
    check(
        "outline is white",
        lit >= 1,
        f"brightness at edge={brightness.tolist()}",
    )
    check(
        "outline is thin (1-3 px)",
        1 <= lit <= 3,
        f"lit pixels in band={lit}",
    )

    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
