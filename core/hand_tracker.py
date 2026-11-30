"""MediaPipe hand tracking wrapper (Tasks API — mediapipe 1.0+)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

# Landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

THUMB_IP = 3
INDEX_PIP = 6
MIDDLE_PIP = 10
RING_PIP = 14
PINKY_PIP = 18

INDEX_MCP = 5
MIDDLE_MCP = 9

_REQUIRED_LANDMARKS = 21

_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "hand_landmarker.task")

VisionRunningMode = mp.tasks.vision.RunningMode


@dataclass
class HandData:
    """Stores data for one detected hand."""
    handedness: str  # 'Left' or 'Right'
    landmarks: List[Tuple[float, float]]  # 21 (x, y) normalised [0..1]


class HandTracker:
    """Detect hands and extract landmarks using MediaPipe Tasks API."""

    def __init__(
        self,
        max_num_hands: int = 2,
        detection_confidence: float = 0.8,
        tracking_confidence: float = 0.8,
        max_detection_dim: int = 640,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.max_detection_dim = max_detection_dim
        self.detected_hands: List[HandData] = []
        self._detector = None

        try:
            base_options = mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH)
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=VisionRunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            logger.error("Failed to create HandLandmarker: %s", exc)
            self._detector = None

        self._timestamp_us: int = 0

    def detect(self, frame_rgb: np.ndarray) -> List[HandData]:
        """Run detection on an RGB frame. Returns hand list."""
        self.detected_hands = []

        if self._detector is None:
            return self.detected_hands

        if frame_rgb is None or frame_rgb.size == 0:
            return self.detected_hands

        # Run detection on a downscaled copy. MediaPipe returns landmarks
        # normalized to [0,1] regardless of input size, and every caller of
        # this data already multiplies by the *display* frame's own width
        # and height (never the detection input's) -- so shrinking the
        # image fed to the model doesn't change how any coordinate is
        # interpreted downstream. Inference cost scales with pixel count,
        # so this is a large, free speedup at capture resolutions above
        # what hand detection actually needs.
        h, w = frame_rgb.shape[:2]
        detect_input = frame_rgb
        longest = max(h, w)
        if longest > self.max_detection_dim:
            scale = self.max_detection_dim / longest
            detect_input = cv2.resize(
                frame_rgb, (max(int(w * scale), 1), max(int(h * scale), 1)),
                interpolation=cv2.INTER_LINEAR,
            )

        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=detect_input)
        except Exception as exc:
            logger.debug("Failed to create mp.Image: %s", exc)
            return self.detected_hands

        self._timestamp_us += 33_333  # ~30 fps pacing

        try:
            result = self._detector.detect_for_video(mp_image, self._timestamp_us)
        except Exception as exc:
            logger.debug("Detection failed: %s", exc)
            return self.detected_hands

        if result is None or not result.hand_landmarks:
            return self.detected_hands

        for i, hand_lms in enumerate(result.hand_landmarks):
            try:
                if hand_lms is None:
                    continue

                landmarks: List[Tuple[float, float]] = []
                for lm in hand_lms:
                    if lm is not None:
                        landmarks.append((lm.x, lm.y))
                    else:
                        landmarks.append((0.5, 0.5))  # fallback

                # Pad or trim to exactly 21 landmarks
                while len(landmarks) < _REQUIRED_LANDMARKS:
                    landmarks.append((0.5, 0.5))
                landmarks = landmarks[:_REQUIRED_LANDMARKS]

                # Determine handedness safely
                label = "Right"
                if result.handedness and i < len(result.handedness):
                    h_list = result.handedness[i]
                    if h_list and len(h_list) > 0:
                        label = h_list[0].category_name

                self.detected_hands.append(HandData(
                    handedness=label,
                    landmarks=landmarks,
                ))
            except Exception as exc:
                logger.debug("Error processing hand %d: %s", i, exc)
                continue

        return self.detected_hands

    def get_landmark_px(
        self, hand: HandData, width: int, height: int, index: int
    ) -> Tuple[int, int]:
        """Return pixel coordinates for any landmark."""
        index = max(0, min(index, len(hand.landmarks) - 1))
        lx, ly = hand.landmarks[index]
        return int(lx * width), int(ly * height)

    def draw_landmarks(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw hand landmarks on the BGR frame using the results already
        computed by detect() this frame (no redundant re-detection)."""
        if not self.detected_hands:
            return frame_bgr

        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        h, w = frame_bgr.shape[:2]

        try:
            connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            for hand in self.detected_hands:
                lms = hand.landmarks
                # Draw connections
                for conn in connections:
                    start, end = conn.start, conn.end
                    if start < len(lms) and end < len(lms):
                        sx, sy = lms[start]
                        ex, ey = lms[end]
                        cv2.line(
                            frame_bgr,
                            (int(sx * w), int(sy * h)),
                            (int(ex * w), int(ey * h)),
                            (0, 255, 0), 2,
                        )
                # Draw landmark dots
                for lx, ly in lms:
                    cv2.circle(
                        frame_bgr,
                        (int(lx * w), int(ly * h)),
                        4, (0, 255, 255), -1,
                    )
        except Exception as exc:
            logger.debug("Error drawing landmarks: %s", exc)

        return frame_bgr

    @property
    def hand_count(self) -> int:
        return len(self.detected_hands)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None
