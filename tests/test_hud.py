"""HUD tests: the minimal overlay that remains — filter indicator,
discreet FPS (top-right), no-frame hint gating, shortcut line — and a
regression guard that the window buttons are really gone.
"""

from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from config.settings import get_settings  # noqa: E402
from ui.hud import HUD  # noqa: E402


def _draw(hud: HUD, frame: np.ndarray, **overrides) -> np.ndarray:
    kwargs = dict(
        fps=30.0,
        filter_name="Night Vision",
        filter_index=0,
        filter_count=8,
        frame_active=True,
    )
    kwargs.update(overrides)
    return hud.draw(frame, **kwargs)


def run() -> int:
    failures = 0
    settings = get_settings()
    w, h = 1920, 1080

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"  {detail}"))
        if not ok:
            failures += 1

    hud = HUD(settings)
    blank = np.full((h, w, 3), 100, dtype=np.uint8)

    # --- 1. Indicator pill is drawn bottom-left ---
    frame = blank.copy()
    _draw(hud, frame)
    check(
        "indicator pill drawn bottom-left",
        not np.array_equal(frame[h - 200 :, :600], blank[h - 200 :, :600]),
    )

    # --- 2. FPS readout sits in the top-right corner ---
    fps_on = blank.copy()
    fps_off = blank.copy()
    _draw(HUD(settings), fps_on, show_fps=True)
    _draw(HUD(settings), fps_off, show_fps=False)
    diff = np.any(fps_on != fps_off, axis=2)
    ys, xs = np.nonzero(diff)
    check("FPS is drawn", len(xs) > 0, "no pixels differ between on/off")
    check(
        "FPS sits in the top-right",
        len(xs) > 0 and int(xs.min()) > w // 2 and int(ys.max()) < 80,
        f"x={int(xs.min()) if len(xs) else 'n/a'}..{int(xs.max()) if len(xs) else 'n/a'} y max={int(ys.max()) if len(xs) else 'n/a'}",
    )

    # --- 3. Hint only while there is no frame ---
    with_frame = blank.copy()
    without_frame = blank.copy()
    _draw(HUD(settings), with_frame, frame_active=True)
    _draw(HUD(settings), without_frame, frame_active=False)
    centre = (slice(int(h * 0.38), int(h * 0.50)), slice(w // 4, 3 * w // 4))
    check(
        "no hint while the frame is active",
        np.array_equal(with_frame[centre], blank[centre]),
    )
    check(
        "hint shown when no frame",
        not np.array_equal(without_frame[centre], blank[centre]),
    )

    # --- 4. Shortcut line along the bottom ---
    check(
        "shortcut line drawn at the bottom",
        not np.array_equal(frame[h - 60 :, :], blank[h - 60 :, :]),
    )

    # --- 5. Regression: the window buttons are gone ---
    check(
        "no window-button API on the HUD",
        not hasattr(hud, "hit_window_button")
        and not hasattr(hud, "hover_window_button")
        and not hasattr(hud, "_btn_boxes"),
    )

    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
