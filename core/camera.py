"""Webcam capture wrapper with aspect-ratio-preserving resize."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Camera:
    """Open and read from a webcam."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self.index = index
        self.target_width = width
        self.target_height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        """Open the webcam. Returns True on success."""
        try:
            self._cap = cv2.VideoCapture(self.index)
            if not self._cap.isOpened():
                logger.error("Cannot open camera %d", self.index)
                return False
            # Request the configured resolution from the webcam
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            return True
        except Exception as exc:
            logger.error("Camera init failed: %s", exc)
            return False

    def _preserve_aspect_ratio(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to target resolution preserving 16:9 aspect ratio.
        
        Uses letterboxing (black bars) if the source aspect ratio differs
        from the target, avoiding any stretching or distortion.
        """
        src_h, src_w = frame.shape[:2]
        if src_w == self.target_width and src_h == self.target_height:
            return frame  # already the exact target size, nothing to do

        target_ratio = self.target_width / self.target_height  # 16/9
        src_ratio = src_w / src_h

        if abs(src_ratio - target_ratio) < 0.01:
            # Aspect ratios match — simple resize
            return cv2.resize(frame, (self.target_width, self.target_height))

        # Scale to fit within target, then letterbox
        if src_ratio > target_ratio:
            # Source is wider — scale by width, add vertical bars
            new_w = self.target_width
            new_h = int(new_w / src_ratio)
        else:
            # Source is taller — scale by height, add horizontal bars
            new_h = self.target_height
            new_w = int(new_h * src_ratio)

        resized = cv2.resize(frame, (new_w, new_h))

        # Create black canvas and center the resized frame
        canvas = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
        y_offset = (self.target_height - new_h) // 2
        x_offset = (self.target_width - new_w) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return canvas

    def read(self) -> Optional[np.ndarray]:
        """Capture, mirror, and resize a frame preserving aspect ratio.
        
        Returns None on failure.
        """
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        # Mirror horizontally for natural interaction
        frame = cv2.flip(frame, 1)
        # Resize preserving aspect ratio (no stretch)
        frame = self._preserve_aspect_ratio(frame)
        return frame

    def release(self) -> None:
        """Release the webcam."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def switch_to(self, index: int) -> bool:
        """Release the current device and open a different camera index.

        Falls back to re-opening the previous index if the new one fails,
        so a bad switch never leaves the app with no camera at all.
        """
        previous = self.index
        self.release()
        self.index = index
        if self.open():
            return True
        self.index = previous
        return self.open()

    @staticmethod
    def list_available(max_index: int = 4) -> List[int]:
        """Probe camera indices 0..max_index-1, returning the ones that
        open and deliver a real frame. Opens and releases each briefly;
        call this before any Camera instance holds a device open, so the
        probe never fights the real capture for the same index.
        """
        available: List[int] = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        available.append(i)
            except Exception:
                pass
            finally:
                cap.release()
        return available
