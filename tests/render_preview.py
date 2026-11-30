"""End-to-end visual check without a webcam: synthetic frames +
synthetic two-hand landmarks pushed through the real pipeline
(portal processor + filters + HUD) and saved to tests/output/.

Run:  python tests/render_preview.py
Then look at the PNGs — no window is opened.
"""

from __future__ import annotations

import pathlib
import sys
from typing import List, Tuple

import cv2
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings  # noqa: E402
from core.hand_tracker import HandData  # noqa: E402
from core.portal_processor import PortalProcessor  # noqa: E402
from filters.filter_bank import FilterBank  # noqa: E402
from ui.hud import HUD  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "output"
Point = Tuple[float, float]


def _scene(w: int = 1920, h: int = 1080) -> np.ndarray:
    """A stand-in webcam feed: gradient background, a bright 'face' blob
    and a few shapes so filter effects are easy to judge."""
    xs = np.linspace(30, 170, w, dtype=np.uint8)
    grad = np.tile(xs, (h, 1))
    img = cv2.merge([grad, grad // 2 + 40, grad // 3 + 60])
    # High-frequency patch under the face so pixelate/RGB split have
    # real content to chew on inside the frame region.
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 12) + (yy // 12)) % 2).astype(bool)
    cy0, cy1, cx0, cx1 = 400, 690, 700, 1220
    patch = img[cy0:cy1, cx0:cx1]
    m = checker[cy0:cy1, cx0:cx1]
    patch[m] = 255 - patch[m]
    img[cy0:cy1, cx0:cx1] = patch
    cv2.circle(img, (w // 2, int(h * 0.36)), 150, (120, 160, 235), -1, cv2.LINE_AA)
    cv2.circle(img, (w // 2 - 55, int(h * 0.33)), 22, (40, 40, 60), -1, cv2.LINE_AA)
    cv2.circle(img, (w // 2 + 55, int(h * 0.33)), 22, (40, 40, 60), -1, cv2.LINE_AA)
    cv2.ellipse(img, (w // 2, int(h * 0.42)), (70, 35), 0, 0, 180, (60, 60, 90), 8, cv2.LINE_AA)
    cv2.rectangle(img, (60, h - 260), (320, h - 60), (200, 140, 60), -1, cv2.LINE_AA)
    cv2.putText(img, "SYNTHETIC FEED", (60, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (230, 230, 230), 3, cv2.LINE_AA)
    return img


def _hand(cx: float, cy: float, thumb: Point, index: Point, handedness: str) -> HandData:
    lms: List[Point] = [(cx, cy)] * 21
    lms = list(lms)
    lms[0] = (cx, cy + 0.10)     # wrist
    lms[4] = thumb               # thumb tip  -> frame corner
    lms[8] = index                # index tip -> frame corner
    lms[9] = (cx, cy)            # middle MCP (palm centre)
    return HandData(handedness=handedness, landmarks=lms)


def _frame_hands(spread: float = 0.25, centre: Point = (0.5, 0.5)) -> List[HandData]:
    """Both hands making an L: index tips up, thumbs down, hands apart."""
    lx, rx = centre[0] - spread, centre[0] + spread
    left = _hand(lx - 0.03, centre[1],
                 thumb=(lx, centre[1] + 0.15), index=(lx, centre[1] - 0.15),
                 handedness="Left")
    right = _hand(rx + 0.03, centre[1],
                  thumb=(rx, centre[1] + 0.15), index=(rx, centre[1] - 0.15),
                  handedness="Right")
    return [left, right]


def run() -> int:
    settings = get_settings()
    bank = FilterBank()
    portal = PortalProcessor(settings, bank)
    hud = HUD(settings)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w, h = settings.frame_width, settings.frame_height
    failures = 0

    # 1) No hands -> hint screen, feed untouched
    frame = _scene(w, h)
    before = frame.copy()
    active = portal.render(frame, [], bank.current_name, now=1000.0)
    hud.draw(frame, fps=30.0, filter_name=bank.current_name,
             filter_index=bank.current_index, filter_count=bank.count,
             frame_active=active, accent=bank.border_color())
    cv2.imwrite(str(OUT_DIR / "preview_no_hands.png"), frame)
    if active:
        print("FAIL  no-hands frame should not be active")
        failures += 1
    else:
        print("PASS  no-hands: no filter region, hint shown")
    # outside region must be untouched: compare a corner patch
    corner_before = before[0:200, 0:200]
    corner_after = frame[0:200, 0:200]
    if np.array_equal(corner_before, corner_after):
        print("PASS  no-hands: corner pixels untouched by filter")
    else:
        print("FAIL  no-hands: corner pixels changed")
        failures += 1

    # 2) Two hands + each filter: region filled, outside untouched
    for i, name in enumerate(bank.names):
        bank.select(i)
        portal = PortalProcessor(settings, bank)  # fresh smoother per shot
        frame = _scene(w, h)
        before = frame.copy()
        now = 2000.0
        active = False
        for step in range(25):  # settle the smoothing
            now += 1 / 30
            active = portal.render(frame, _frame_hands(), name, now=now)
        hud.draw(frame, fps=30.0, filter_name=name, filter_index=i,
                 filter_count=bank.count, frame_active=active,
                 accent=bank.border_color(name))

        path = OUT_DIR / f"preview_{i + 1}_{name.lower().replace(' ', '_')}.png"
        cv2.imwrite(str(path), frame)

        ok = active
        # Outside the quad (top strip) must be untouched *by the filter*.
        # The HUD's FPS text legitimately lives in the top-right corner,
        # so exclude the last 400 columns from the comparison.
        strip_ok = np.array_equal(before[0:120, : w - 400], frame[0:120, : w - 400])
        # inside must differ
        cy0, cy1 = int(h * 0.40), int(h * 0.60)
        cx0, cx1 = int(w * 0.44), int(w * 0.56)
        inside_diff = int(np.mean(
            np.abs(before[cy0:cy1, cx0:cx1].astype(np.int16)
                   - frame[cy0:cy1, cx0:cx1].astype(np.int16))
        ))
        status = ok and strip_ok and inside_diff > 3
        print(
            f"{'PASS' if status else 'FAIL'}  {name}: active={ok} "
            f"outside_untouched={strip_ok} inside_diff={inside_diff} -> {path.name}"
        )
        if not status:
            failures += 1

    # 3) Rotated / tilted frame still renders
    portal = PortalProcessor(settings, bank)
    frame = _scene(w, h)
    before = frame.copy()
    now = 3000.0
    tilted = [
        _hand(0.30, 0.42, thumb=(0.24, 0.52), index=(0.40, 0.30), handedness="Left"),
        _hand(0.70, 0.62, thumb=(0.78, 0.74), index=(0.60, 0.50), handedness="Right"),
    ]
    active = False
    for _ in range(25):
        now += 1 / 30
        active = portal.render(frame, tilted, bank.current_name, now=now)
    cv2.imwrite(str(OUT_DIR / "preview_tilted_frame.png"), frame)
    strip_ok = np.array_equal(before[0:120, :], frame[0:120, :])
    ok = active and strip_ok
    print(f"{'PASS' if ok else 'FAIL'}  tilted frame renders, outside untouched")
    if not ok:
        failures += 1

    print(f"\nArtefacts written to {OUT_DIR}")
    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
