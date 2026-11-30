"""Screenshot utilities."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def save_screenshot(frame: np.ndarray, directory: str = "screenshots") -> str:
    """Save the current frame and return the file path."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"cap_{timestamp}.png"
    filepath = path / filename

    cv2.imwrite(str(filepath), frame)
    return str(filepath)
