"""Centralized configuration for AR Hand Filter (hand-frame filter app)."""

from dataclasses import dataclass


@dataclass
class Settings:
    """All configurable values in one place."""

    # --- Camera ---
    camera_index: int = 0
    frame_width: int = 1920
    frame_height: int = 1080
    # How many device indices to probe at startup when building the list
    # of cameras the C key can cycle through (0..camera_probe_limit-1)
    camera_probe_limit: int = 4
    mirror: bool = True

    # --- MediaPipe hand tracking ---
    max_num_hands: int = 2
    detection_confidence: float = 0.8
    tracking_confidence: float = 0.8
    # Detection runs on a copy downscaled to this many pixels on the long
    # edge (display/capture resolution is unaffected). Lower = faster.
    max_detection_dim: int = 640

    # --- Gesture: pinch to change filter ---
    # thumb-tip <-> index-tip distance divided by palm size (wrist ->
    # middle MCP), both in pixels. Normalised so it works at any distance
    # from the camera. Frame formation keeps these two tips apart, so the
    # gesture never conflicts with holding the frame. Kept fairly strict
    # (0.35) because twisting a hand can bring the two tips close in
    # projection without an actual pinch.
    pinch_ratio: float = 0.35
    # The pinch must be HELD this long before it fires. A transient
    # thumb/index crossing while twisting a hand lasts a few frames and
    # is rejected; a deliberate pinch is held far longer.
    pinch_hold: float = 0.12
    # Minimum seconds between two filter changes (in addition to the
    # rising-edge requirement, so holding a pinch never cycles filters).
    pinch_cooldown: float = 0.6

    # --- Frame geometry ---
    # EMA time constant for smoothing the four frame corners (seconds).
    # Smaller = snappier, larger = calmer.
    smooth_tau: float = 0.07
    # Grow the quad slightly outward from its centroid so the filter
    # region reaches just past the fingertips.
    frame_expand: float = 1.08
    # Quads smaller than this (px^2, convex-hull area) are not rendered.
    min_frame_area: int = 800
    # Keep showing the frame this long after a hand leaves the frame,
    # so a briefly lost hand (motion blur, a twist that occludes the
    # thumb) doesn't make the effect flicker off.
    hand_grace_ms: int = 500
    # When the tracked quad momentarily fails the size checks (a hand
    # twisted edge-on projects to a thin sliver), keep drawing the last
    # good quad for this long instead of dropping the frame. Hands
    # actually leaving the frame is governed by hand_grace_ms, not this.
    degenerate_grace_ms: int = 700

    # --- UI ---
    show_landmarks: bool = False
    show_fps: bool = True

    # --- Misc ---
    screenshot_dir: str = "screenshots"
    # Frame outline: a single thin white line, no glow, no accent colour.
    portal_border_thickness: int = 1
    # Virtual camera output (toggled with V; requires a system backend
    # such as OBS Virtual Camera to be installed)
    virtual_cam_fps: int = 30


def get_settings() -> Settings:
    """Return the default settings instance."""
    return Settings()
