"""Portal rendering: applies the selected filter inside the two-hand frame.

The geometry (which four corners, smoothed and ordered) comes from
``FrameSmoother``; this module only composites: filter the quad's
bounding-box region, copy it back through a polygon mask so everything
outside the frame stays the untouched webcam feed, then draw a thin
white outline around the boundary. The outline follows the polygon
verbatim, so when a hand twist crosses the quad it draws the two-lobe
("two diamonds") shape too.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import Settings
from core.frame_geometry import FrameSmoother
from core.hand_tracker import HandData
from filters.filter_bank import FilterBank
from utils.geometry import clip_polygon, convex_hull, polygon_area


class PortalProcessor:
    """Render the filtered frame region for a list of detected hands."""

    def __init__(
        self,
        settings: Settings,
        filter_bank: FilterBank,
        smoother: Optional[FrameSmoother] = None,
    ) -> None:
        self.settings = settings
        self.filter_bank = filter_bank
        self.smoother = smoother or FrameSmoother(settings)
        # Last directly-rendered quad, bridged over momentary degenerate
        # configurations (hand twisted edge-on -> thin sliver) so the
        # frame never blinks out mid-motion.
        self._held_points: Optional[List[Tuple[int, int]]] = None
        self._held_t: float = -1e9

    def reset(self) -> None:
        """Forget all smoothing state (e.g. after a camera switch)."""
        self.smoother.reset()
        self._held_points = None
        self._held_t = -1e9

    def render(
        self,
        frame: np.ndarray,
        hands: Sequence[HandData],
        filter_name: str,
        now: Optional[float] = None,
    ) -> bool:
        """Render the frame region onto *frame* in place.

        Returns True when a two-hand frame was drawn this frame, False
        when there is none (missing hands, frame too small, error).
        Never raises: a transient failure must not kill the capture loop.
        """
        try:
            now = time.perf_counter() if now is None else now
            quad = self.smoother.update(hands, now=now)
            if quad is None:
                # Hands are genuinely gone (past the smoother's grace):
                # drop the bridge too, so no stale frame ever resurrects.
                self._held_points = None
                self._held_t = -1e9
                return False

            h, w = frame.shape[:2]
            points: List[Tuple[int, int]] = [
                (int(round(x * w)), int(round(y * h))) for x, y in quad
            ]
            if self._render_quad(frame, points, filter_name):
                self._held_points = points
                self._held_t = now
                return True

            # The tracked quad failed the size checks this frame — most
            # likely a hand twisted edge-on, projecting to a sliver.
            # Bridge with the last good quad for a short while instead
            # of blinking the frame out; hands still tracked (the
            # smoother returned a quad) is what makes this legitimate.
            if (
                self._held_points is not None
                and (now - self._held_t) * 1000.0
                <= self.settings.degenerate_grace_ms
            ):
                return self._render_quad(frame, self._held_points, filter_name)
            return False
        except Exception:
            return False

    # ------------------------------------------------------------------

    def _render_quad(
        self,
        frame: np.ndarray,
        points: List[Tuple[int, int]],
        filter_name: str,
    ) -> bool:
        h, w = frame.shape[:2]
        if len(points) < 3:
            return False

        points = clip_polygon(points, w, h)
        pts_arr = np.array(points, dtype=np.int32)

        # Size cull on the convex hull of the four corners: the hull
        # area stays meaningful even when the frame is twisted into a
        # self-intersecting bowtie (the signed polygon area would cancel
        # out there), while a genuinely degenerate sliver is culled.
        if polygon_area(convex_hull(points)) < self.settings.min_frame_area:
            return False

        x_min = max(int(pts_arr[:, 0].min()), 0)
        y_min = max(int(pts_arr[:, 1].min()), 0)
        x_max = min(int(pts_arr[:, 0].max()), w - 1)
        y_max = min(int(pts_arr[:, 1].max()), h - 1)
        if (x_max - x_min) < 4 or (y_max - y_min) < 4:
            return False

        roi = frame[y_min:y_max, x_min:x_max].copy()
        if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
            return False

        filtered = self.filter_bank.apply(roi, filter_name)
        if filtered is None or filtered.shape != roi.shape:
            return False

        # Polygon mask relative to the bounding box. fillPoly (not
        # fillConvexPoly) handles any corner arrangement, including the
        # self-intersecting bowtie a twisted hand produces — both lobes
        # get filled, which is the "two diamonds" look.
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        shifted = pts_arr.copy()
        shifted[:, 0] -= x_min
        shifted[:, 1] -= y_min
        cv2.fillPoly(mask, [shifted], 255)

        # fillPoly produces a binary mask, so a masked copy is exactly
        # equivalent to an alpha blend here and far cheaper.
        cv2.copyTo(filtered, mask, roi)
        frame[y_min:y_max, x_min:x_max] = roi

        self._draw_outline(frame, pts_arr)
        return True

    def _draw_outline(self, frame: np.ndarray, pts_arr: np.ndarray) -> None:
        """One thin white line around the frame boundary.

        Deliberately plain: no glow, no accent colour, one pixel wide.
        Because it follows the polygon verbatim, a twisted (crossed)
        frame shows the X of its two lobes for free.
        """
        thickness = max(self.settings.portal_border_thickness, 1)
        cv2.polylines(frame, [pts_arr], True, (255, 255, 255), thickness, cv2.LINE_AA)
