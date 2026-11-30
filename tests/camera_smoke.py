"""Real-webcam smoke test: opens the camera through the app's own
Camera class, runs MediaPipe hand detection for N frames, measures
throughput and saves one raw frame.

Run:  python tests/camera_smoke.py

This verifies the *pipeline* (camera -> tracker -> timing). It cannot
verify that a human makes a good two-hand frame — that needs a person
in front of the camera. Hand detection on this machine is only counted,
never asserted, because no one may be in front of the webcam.
"""

from __future__ import annotations

import pathlib
import sys
import time

import cv2

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings  # noqa: E402
from core.camera import Camera  # noqa: E402
from core.hand_tracker import HandTracker  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "output"
FRAMES = 90


def main() -> int:
    settings = get_settings()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cams = Camera.list_available(settings.camera_probe_limit)
    if not cams:
        print("FAIL  no camera available")
        return 1
    print(f"       cameras found: {cams}")

    camera = Camera(cams[0], settings.frame_width, settings.frame_height)
    if not camera.open():
        print(f"FAIL  cannot open camera {cams[0]}")
        return 1

    tracker = HandTracker(
        max_num_hands=settings.max_num_hands,
        detection_confidence=settings.detection_confidence,
        tracking_confidence=settings.tracking_confidence,
        max_detection_dim=settings.max_detection_dim,
    )
    if tracker._detector is None:
        print("FAIL  HandLandmarker did not load")
        camera.release()
        return 1

    hands_frames = 0
    max_hands = 0
    t0 = time.perf_counter()
    first_frame = None
    try:
        for i in range(FRAMES):
            frame = camera.read()
            if frame is None:
                print(f"FAIL  camera.read() failed at frame {i}")
                return 1
            if first_frame is None:
                first_frame = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.detect(rgb)
            if hands:
                hands_frames += 1
                max_hands = max(max_hands, len(hands))
    finally:
        elapsed = time.perf_counter() - t0
        tracker.close()
        camera.release()

    fps = FRAMES / elapsed
    path = OUT_DIR / "camera_frame.png"
    if first_frame is not None:
        cv2.imwrite(str(path), first_frame)

    print(f"       {FRAMES} frames in {elapsed:.2f}s -> {fps:.1f} FPS (capture+tracking)")
    print(f"       frames with >=1 hand: {hands_frames}/{FRAMES}, max hands: {max_hands}")
    print(f"       sample frame -> {path}")

    # Contract: pipeline runs without errors at a usable rate.
    # Hand presence is informational (may be an empty room).
    if fps < 5:
        print(f"FAIL  throughput too low ({fps:.1f} FPS)")
        return 1
    print(f"PASS  camera + tracker pipeline healthy at {fps:.1f} FPS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
