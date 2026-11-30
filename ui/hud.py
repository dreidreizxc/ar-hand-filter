"""Minimal on-frame UI: filter indicator, discreet FPS, setup hint.

Everything else (titles, mode panels, neon borders, control lists,
window buttons) was removed — the camera feed *is* the interface.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import Settings

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE = (245, 245, 245)
_DIM = (165, 165, 165)
_HINT = (210, 210, 210)
_DIMMER = (130, 130, 130)
_DARK = (18, 18, 18)


def _put(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Text with a 1 px drop shadow: readable on any feed without the
    heavy outline that swallows small glyphs."""
    cv2.putText(
        frame, text, (x + 1, y + 1), _FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA
    )
    cv2.putText(frame, text, (x, y), _FONT, scale, color, thickness, cv2.LINE_AA)


def _size(text: str, scale: float, thickness: int = 1) -> Tuple[int, int]:
    return cv2.getTextSize(text, _FONT, scale, thickness)[0]


class HUD:
    """Draws the minimal overlay and shows short-lived notifications."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._toast: Optional[str] = None
        self._toast_color: Tuple[int, int, int] = _WHITE
        self._toast_end: float = 0.0
        self._indicator_top: int = 0

    # ------------------------------------------------------------------
    # Notifications
    # ------------------------------------------------------------------

    def notify(
        self,
        text: str,
        color: Tuple[int, int, int] = _WHITE,
        duration: float = 1.4,
    ) -> None:
        """Show a short toast above the filter indicator."""
        self._toast = text
        self._toast_color = color
        self._toast_end = time.perf_counter() + duration

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        *,
        fps: float,
        filter_name: str,
        filter_index: int,
        filter_count: int,
        frame_active: bool,
        accent: Tuple[int, int, int] = _WHITE,
        show_fps: bool = True,
    ) -> np.ndarray:
        """Draw the overlay onto the frame in place and return it."""
        h, w = frame.shape[:2]
        s = max(w / 1920.0, 0.55)  # keep text proportionate to the window

        self._draw_indicator(frame, filter_name, filter_index, filter_count, accent, s)
        self._draw_toast(frame, s)
        if show_fps:
            self._draw_fps(frame, fps, s)
        if not frame_active:
            self._draw_hint(frame, s)
        self._draw_shortcuts(frame, h, s)
        return frame

    # ------------------------------------------------------------------

    def _draw_indicator(
        self,
        frame: np.ndarray,
        name: str,
        index: int,
        count: int,
        accent: Tuple[int, int, int],
        s: float,
    ) -> None:
        """Bottom-left pill: current filter + position in the cycle."""
        label = f"{name.upper()}   {index + 1}/{count}"
        scale = 0.62 * s
        tw, th = _size(label, scale, 2)
        pad_x, pad_y = int(14 * s), int(9 * s)
        margin = int(22 * s)

        x0 = margin
        y0 = frame.shape[0] - margin - th - 2 * pad_y
        x1 = x0 + tw + 2 * pad_x
        y1 = frame.shape[0] - margin

        # Translucent backing so the label reads on bright feeds.
        roi = frame[y0:y1, x0:x1]
        plate = np.full_like(roi, _DARK)
        frame[y0:y1, x0:x1] = cv2.addWeighted(plate, 0.55, roi, 0.45, 0)

        # Accent underline in the active filter's colour.
        cv2.line(
            frame,
            (x0, y1 - max(1, int(2 * s))),
            (x1, y1 - max(1, int(2 * s))),
            accent,
            max(1, int(2 * s)),
        )
        _put(frame, label, x0 + pad_x, y0 + pad_y + th, scale, _WHITE, 2)
        self._indicator_top = y0

    def _draw_toast(self, frame: np.ndarray, s: float) -> None:
        """Short-lived confirmation line above the indicator."""
        if not self._toast or time.perf_counter() >= self._toast_end:
            return
        _put(
            frame,
            self._toast,
            int(22 * s),
            max(self._indicator_top - int(12 * s), int(20 * s)),
            0.5 * s,
            self._toast_color,
            1,
        )

    def _draw_fps(self, frame: np.ndarray, fps: float, s: float) -> None:
        text = f"{fps:.0f} FPS"
        scale = 0.45 * s
        tw, _ = _size(text, scale, 1)
        _put(
            frame,
            text,
            frame.shape[1] - int(20 * s) - tw,
            int(30 * s),
            scale,
            _DIM,
            1,
        )

    def _draw_hint(self, frame: np.ndarray, s: float) -> None:
        """Centered instructions shown only while there is no frame.
        Uses a double drop shadow so it stays readable over bright feeds."""
        h, w = frame.shape[:2]
        line1 = "Make a frame with both hands"
        line2 = "thumb + index of each hand"
        scale1, scale2 = 0.95 * s, 0.55 * s
        tw1, _ = _size(line1, scale1, 2)
        tw2, _ = _size(line2, scale2, 1)
        x1, y1 = (w - tw1) // 2, int(h * 0.42)
        x2, y2 = (w - tw2) // 2, int(h * 0.42 + 38 * s)
        for dx, dy in ((2, 2), (1, 1)):
            cv2.putText(frame, line1, (x1 + dx, y1 + dy), _FONT, scale1,
                        (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, line2, (x2 + dx, y2 + dy), _FONT, scale2,
                        (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, line1, (x1, y1), _FONT, scale1, _HINT, 2, cv2.LINE_AA)
        cv2.putText(frame, line2, (x2, y2), _FONT, scale2, _DIM, 1, cv2.LINE_AA)

    def _draw_shortcuts(self, frame: np.ndarray, h: int, s: float) -> None:
        """One dim line with the keyboard shortcuts (always visible)."""
        text = "1-8 filter   N/P cycle   S snapshot   C camera   Q quit"
        scale = 0.46 * s
        tw, _ = _size(text, scale, 1)
        _put(
            frame,
            text,
            (frame.shape[1] - tw) // 2,
            h - int(16 * s),
            scale,
            _DIMMER,
            1,
        )
