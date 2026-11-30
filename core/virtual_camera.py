"""Optional virtual webcam output, so the composited feed can be picked up
as a camera source in apps like Zoom, Discord, or OBS.

Requires a system virtual-camera backend to be installed (e.g. OBS Studio's
"OBS Virtual Camera", which registers itself system-wide). If none is
available, start() reports the failure instead of raising — this feature is
opt-in and must never take down the main capture loop.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pyvirtualcam
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False


class VirtualCamOutput:
    """Streams BGR frames to a system virtual camera device, if available."""

    def __init__(self, width: int, height: int, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._cam: Optional["pyvirtualcam.Camera"] = None

    @property
    def is_active(self) -> bool:
        return self._cam is not None

    def start(self) -> Optional[str]:
        """Open the virtual camera. Returns an error message on failure, else None."""
        if self._cam is not None:
            return None
        if not _AVAILABLE:
            return "pyvirtualcam not installed"
        try:
            self._cam = pyvirtualcam.Camera(
                width=self.width,
                height=self.height,
                fps=self.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
            logger.info("Virtual camera started: %s", self._cam.device)
            return None
        except Exception as exc:
            logger.error("Failed to start virtual camera: %s", exc)
            self._cam = None
            return str(exc)

    def send(self, frame_bgr: np.ndarray) -> None:
        """Send a BGR frame to the virtual camera. No-op if not active."""
        if self._cam is None:
            return
        try:
            self._cam.send(frame_bgr)
            self._cam.sleep_until_next_frame()
        except Exception as exc:
            logger.debug("Virtual camera send failed: %s", exc)

    def stop(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
