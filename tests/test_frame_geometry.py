"""Frame geometry tests: quad corners, orientation independence,
smoothing, graceful loss of hands, stability when MediaPipe reorders
its hand results, and — critically — twist behaviour: the outline must
never blink out or snap, and must actually cross itself into a two-lobe
("two diamonds") shape when a hand is twisted."""

from __future__ import annotations

import math
import pathlib
import sys
from typing import List, Sequence, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from config.settings import get_settings  # noqa: E402
from core.frame_geometry import FrameSmoother  # noqa: E402
from core.hand_tracker import HandData  # noqa: E402

Point = Tuple[float, float]


def _hand(
    cx: float,
    cy: float,
    thumb: Point,
    index: Point,
    handedness: str = "Left",
) -> HandData:
    """Synthetic 21-landmark hand: thumb tip (4) and index tip (8) where
    we want them, the rest clustered around the palm centre."""
    lms: List[Point] = [(cx, cy)] * 21
    lms = list(lms)
    lms[0] = (cx, cy + 0.10)          # wrist (below palm)
    lms[4] = thumb                    # thumb tip
    lms[8] = index                    # index tip
    lms[9] = (cx, cy)                 # middle MCP ≈ palm centre
    return HandData(handedness=handedness, landmarks=lms)


def _reference_hands() -> List[HandData]:
    """Two hands side by side forming a rectangle: index tips up, thumbs
    down — the TikTok-style pose."""
    left = _hand(0.28, 0.50, thumb=(0.25, 0.65), index=(0.25, 0.35), handedness="Left")
    right = _hand(0.72, 0.50, thumb=(0.75, 0.65), index=(0.75, 0.35), handedness="Right")
    return [left, right]


def _rotate(pts: Sequence[Point], deg: float, cx=0.5, cy=0.5) -> List[Point]:
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [
        (cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca)
        for x, y in pts
    ]


def _rotated_hands(deg: float) -> List[HandData]:
    out = []
    for hand in _reference_hands():
        lms = _rotate(hand.landmarks, deg)
        out.append(HandData(handedness=hand.handedness, landmarks=lms))
    return out


def _is_simple_polygon(pts: Sequence[Point]) -> bool:
    """True when no non-adjacent edges of the polygon intersect."""
    n = len(pts)

    def seg_int(p1, p2, p3, p4) -> bool:
        def orient(a, b, c) -> float:
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
        o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
        return o1 * o2 < 0 and o3 * o4 < 0

    for i in range(n):
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # adjacent edges share a vertex
            if seg_int(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return False
    return True


def _shoelace(pts: Sequence[Point]) -> float:
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _nearest(quad: Sequence[Point], target: Point) -> float:
    return min(math.hypot(p[0] - target[0], p[1] - target[1]) for p in quad)


def run() -> int:
    failures = 0
    settings = get_settings()

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"  {detail}"))
        if not ok:
            failures += 1

    # --- 1. Reference pose: quad corners are the four fingertips ---
    smoother = FrameSmoother(settings)
    t = 1000.0
    quad = smoother.update(_reference_hands(), now=t)
    check("reference pose produces a quad", quad is not None and len(quad) == 4)
    if quad:
        expand = settings.frame_expand
        expected = [
            (0.5 + (0.25 - 0.5) * expand, 0.5 + (0.35 - 0.5) * expand),  # L index
            (0.5 + (0.25 - 0.5) * expand, 0.5 + (0.65 - 0.5) * expand),  # L thumb
            (0.5 + (0.75 - 0.5) * expand, 0.5 + (0.35 - 0.5) * expand),  # R index
            (0.5 + (0.75 - 0.5) * expand, 0.5 + (0.65 - 0.5) * expand),  # R thumb
        ]
        worst = max(_nearest(quad, e) for e in expected)
        check("corners match the four fingertips", worst < 0.01, f"max error={worst:.4f}")
        check("quad is a simple polygon", _is_simple_polygon(quad))
        check("quad has real area", _shoelace(quad) > 0.05, f"area={_shoelace(quad):.3f}")

    # --- 2. Any rotation still yields a simple, non-degenerate quad ---
    bad = []
    for deg in range(0, 360, 15):
        s = FrameSmoother(settings)
        q = s.update(_rotated_hands(deg), now=t)
        if q is None or not _is_simple_polygon(q) or _shoelace(q) < 1e-4:
            bad.append(deg)
    check("simple polygon at every 15° rotation", not bad, f"failed at {bad}")

    # --- 3. One hand only -> no frame ---
    s = FrameSmoother(settings)
    check(
        "single hand yields no frame",
        s.update([_reference_hands()[0]], now=t) is None,
    )

    # --- 4. Missing hands: grace period, then the frame disappears ---
    s = FrameSmoother(settings)
    s.update(_reference_hands(), now=t)
    lost = s.update([], now=t + 0.1)   # within grace (500 ms)
    check("frame survives a brief hand loss", lost is not None)
    gone = s.update([], now=t + 0.8)   # past grace
    check("frame disappears after grace", gone is None)

    # --- 5. Smoothing reduces jitter without freezing ---
    # Measured on the smoothed slot corner itself (the polygon's vertex
    # order is a fixed slot cycle, so slot indices are the stable
    # identifiers).
    s = FrameSmoother(settings)
    rng = np.random.default_rng(11)
    raw_series: List[Point] = []
    sm_series: List[Point] = []
    now = t
    for _ in range(80):
        now += 1 / 30
        hands = _reference_hands()
        jitter = (rng.normal(0, 0.02), rng.normal(0, 0.02))
        lms = list(hands[0].landmarks)
        lms[8] = (0.25 + jitter[0], 0.35 + jitter[1])
        hands[0] = HandData(handedness="Left", landmarks=lms)
        s.update(hands, now=now)
        raw_series.append(jitter)
        sm_series.append(s.slots[0].index)

    start = 11  # skip warm-up
    raw_d = [
        math.dist(raw_series[i], raw_series[i - 1])
        for i in range(start, len(raw_series))
    ]
    sm_d = [
        math.dist(sm_series[i], sm_series[i - 1])
        for i in range(start, len(sm_series))
    ]
    if raw_d and sm_d:
        mean_in = sum(raw_d) / len(raw_d)
        mean_out = sum(sm_d) / len(sm_d)
        check(
            "smoothing dampens landmark jitter",
            mean_out < mean_in * 0.7,
            f"in={mean_in:.4f} out={mean_out:.4f}",
        )
    else:
        check("smoothing dampens landmark jitter", False, "no samples collected")

    # --- 6. MediaPipe reordering hands doesn't scramble the quad ---
    s = FrameSmoother(settings)
    hands = _reference_hands()
    q1 = s.update(hands, now=t)
    q2 = s.update(list(reversed(hands)), now=t + 1 / 30)
    if q1 and q2:
        # compare as unordered point sets: same corners either way
        worst = max(min(math.hypot(a[0] - b[0], a[1] - b[1]) for b in q2) for a in q1)
        check("hand order does not affect the quad", worst < 0.02, f"max delta={worst:.4f}")
    else:
        check("hand order does not affect the quad", False, "quad missing")

    # --- 7. No hands at all from a cold start -> None, no exception ---
    s = FrameSmoother(settings)
    check("cold start with no hands", s.update([], now=t) is None)

    # --- 8. Twisting a hand through 360 degrees: continuous, never lost ---
    # One hand's thumb+index orbit its palm while the other hand stays
    # put. Contract:
    #   * the frame never disappears (the slots survive the motion),
    #   * no vertex ever jumps — a geometry-driven ordering (angular
    #     sort) permutes vertices at the collinear moment of the twist,
    #     which shows up as a large per-frame displacement,
    #   * the twist itself works: the outline genuinely deforms into a
    #     crossed two-lobe bowtie mid-rotation instead of being locked
    #     into a convex hull that refuses to twist.
    s = FrameSmoother(settings)
    base = _reference_hands()
    palm = (0.28, 0.50)
    quads: List[List[Point]] = []
    missing = 0
    now = t
    for step in range(121):  # 0..360 deg in 3 deg steps
        now += 1 / 30.0
        a = math.radians(step * 3)
        ca, sa = math.cos(a), math.sin(a)

        def orbit(p: Point) -> Point:
            dx, dy = p[0] - palm[0], p[1] - palm[1]
            return (palm[0] + dx * ca - dy * sa, palm[1] + dx * sa + dy * ca)

        lms = list(base[0].landmarks)
        lms[4] = orbit((0.25, 0.65))  # thumb tip circles the palm
        lms[8] = orbit((0.25, 0.35))  # index tip circles the palm
        hands = [HandData(handedness="Left", landmarks=lms), base[1]]
        quad = s.update(hands, now=now)
        if step < 10:
            continue
        if quad is None:
            missing += 1
            continue
        quads.append(quad)

    check("twist: frame never disappears", missing == 0, f"missing={missing}")

    # Vertex continuity: each polygon vertex stays within a small
    # distance of where it was one frame ago. A snapping ordering
    # permutes vertices and shows up as a jump of a fraction of the
    # frame width.
    jumps = []
    worst_d = 0.0
    for i in range(1, len(quads)):
        for a_pt, b_pt in zip(quads[i], quads[i - 1]):
            d = math.hypot(a_pt[0] - b_pt[0], a_pt[1] - b_pt[1])
            worst_d = max(worst_d, d)
            if d > 0.05:
                jumps.append((i, round(d, 3)))
    check(
        "twist: outline never snaps (vertices continuous)",
        not jumps,
        f"worst jump={worst_d:.3f}, jumps={jumps[:3]}",
    )

    # The twist must be real: a plain rectangle at rest...
    check("twist: rectangle at rest", _is_simple_polygon(quads[0]))
    # ...and a crossed two-lobe outline once the hand is turned over
    # (quads[k] is step k+10, so index 50 = 180 degrees).
    check(
        "twist: 180 deg -> crossed two-lobe outline",
        not _is_simple_polygon(quads[50]),
        f"quad={[(round(x, 2), round(y, 2)) for x, y in quads[50]]}",
    )
    lobes = sum(1 for q in quads if not _is_simple_polygon(q))
    check(
        "twist: part of the rotation is crossed (2 lobes visible)",
        lobes > 10,
        f"crossed frames={lobes}/{len(quads)}",
    )

    # --- 9. Corner ordering: fixed slot cycle, twistable by design ---
    from core.frame_geometry import order_frame_corners

    # Reference pose in slot order [t0, i0, t1, i1].
    ref = [(0.25, 0.65), (0.25, 0.35), (0.75, 0.65), (0.75, 0.35)]
    o1 = order_frame_corners(ref)
    check(
        "ordering is a pure permutation of the four corners",
        sorted(o1) == sorted(ref),
        f"out={o1}",
    )
    check("upright pose -> simple rectangle", _is_simple_polygon(o1))

    # The same pose with the slots swapped (slot 0 holds the right
    # hand) must also be simple — the cycle is symmetric.
    ref_swapped = [(0.75, 0.65), (0.75, 0.35), (0.25, 0.65), (0.25, 0.35)]
    check(
        "swapped slots -> still simple",
        _is_simple_polygon(order_frame_corners(ref_swapped)),
    )

    # Twisting the left hand 180 degrees turns the outline into a
    # crossed two-lobe bowtie — the "two diamonds" effect. This is the
    # intended behaviour: the outline follows the twist instead of a
    # convex hull silently refusing it.
    twisted = [(0.31, 0.35), (0.31, 0.65), (0.75, 0.65), (0.75, 0.35)]
    o3 = order_frame_corners(twisted)
    check(
        "twisted hand -> crossed two-lobe outline",
        not _is_simple_polygon(o3),
        f"out={o3}",
    )

    # Crossing the self-intersection moves each vertex by only the
    # slide distance — an angular ordering would swap vertices wholesale
    # at exactly this moment.
    a_side = order_frame_corners(
        [(0.31, 0.34), (0.31, 0.66), (0.75, 0.65), (0.75, 0.35)]
    )
    b_side = order_frame_corners(
        [(0.31, 0.36), (0.31, 0.64), (0.75, 0.65), (0.75, 0.35)]
    )
    slide = max(
        math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(a_side, b_side)
    )
    check(
        "crossing transition moves vertices by only the slide",
        slide < 0.03,
        f"max vertex move={slide:.4f}",
    )

    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
