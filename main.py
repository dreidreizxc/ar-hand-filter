"""AR Hand Filter – desktop webcam app: form a frame with both hands and
the selected filter appears inside it.

The window is a live mirror of your webcam. Hold up both hands and make
an "L" with the thumb and index finger of each hand: the quadrilateral
between those four fingertips becomes the filter region; everything
outside it stays the normal camera feed. Pinch (thumb to index) to
cycle filters, or use the number keys.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time

import cv2
import numpy as np

from config.settings import Settings, get_settings
from core.camera import Camera
from core.gesture_detector import GestureDetector
from core.hand_tracker import HandTracker
from core.portal_processor import PortalProcessor
from core.virtual_camera import VirtualCamOutput
from filters.filter_bank import FilterBank
from ui.hud import HUD
from utils.fps import FPSCounter
from utils.screenshot import save_screenshot

# Keyboard key constants
K_QUIT = ord("q")
K_NEXT = ord("n")
K_PREV = ord("p")
K_LANDMARKS = ord("h")
K_SCREENSHOT = ord("s")
K_RESET = ord("r")
K_VCAM = ord("v")
K_CAMERA = ord("c")
K_FULLSCREEN = ord("f")
K_MINIMIZE = ord("m")
# Direct filter selection: keys '1'..'9'
FILTER_KEYS = {ord(str(d)): d - 1 for d in range(1, 10)}

WINDOW_TITLE = "AR Hand Filter by dwei2x"


def _minimize_window(title: str) -> bool:
    """Minimize the app window to the taskbar (Windows, best-effort).

    Used by the on-screen minimize button and the M key. Returns False
    when the window cannot be found or the platform is not Windows —
    the caller then shows a toast instead of failing silently.
    """
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return False
        user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
        return bool(user32.IsIconic(hwnd))
    except Exception:
        return False


def _placeholder(settings: Settings, message: str = "Waiting for camera...") -> np.ndarray:
    """Frame shown while the camera is unavailable, so the window never
    freezes or disappears."""
    frame = np.zeros((settings.frame_height, settings.frame_width, 3), dtype=np.uint8)
    scale = settings.frame_width / 1920.0
    text = message
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, 2)
    org = (
        (settings.frame_width - tw) // 2,
        (settings.frame_height + th) // 2,
    )
    cv2.putText(
        frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (60, 60, 255), 2, cv2.LINE_AA
    )
    hint = "Q quits"
    (hw, hh), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, 1)
    cv2.putText(
        frame,
        hint,
        ((settings.frame_width - hw) // 2, org[1] + int(50 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * scale,
        (150, 150, 150),
        1,
        cv2.LINE_AA,
    )
    return frame


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AR Hand Filter hand-frame filter")
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        help="run N frames then exit cleanly (smoke testing; 0 = normal run)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()

    # --- Camera ---
    available_cameras = Camera.list_available(settings.camera_probe_limit)

    camera_index = settings.camera_index
    if available_cameras and camera_index not in available_cameras:
        print(
            f"[AR Hand Filter] Configured camera {camera_index} not found; "
            f"using {available_cameras[0]} instead."
        )
        camera_index = available_cameras[0]

    camera = Camera(camera_index, settings.frame_width, settings.frame_height)
    if not camera.open():
        print("[ERROR] Cannot open webcam. Please check your camera settings.")
        sys.exit(1)

    if camera.index not in available_cameras:
        available_cameras.append(camera.index)
        available_cameras.sort()

    # --- MediaPipe ---
    tracker = HandTracker(
        max_num_hands=settings.max_num_hands,
        detection_confidence=settings.detection_confidence,
        tracking_confidence=settings.tracking_confidence,
        max_detection_dim=settings.max_detection_dim,
    )
    if tracker._detector is None:
        print("[ERROR] MediaPipe HandLandmarker failed to load.")
        print("        Make sure hand_landmarker.task exists in the project root.")
        camera.release()
        sys.exit(1)

    # --- App components ---
    filter_bank = FilterBank()
    gesture_detector = GestureDetector(settings)
    portal_processor = PortalProcessor(settings, filter_bank)
    hud = HUD(settings)
    fps_counter = FPSCounter()
    vcam = VirtualCamOutput(
        settings.frame_width, settings.frame_height, fps=settings.virtual_cam_fps
    )

    show_landmarks = settings.show_landmarks
    screenshot_flash = 0.0
    read_failures = 0
    frames_run = 0

    # --- Window: opens windowed with the native minimize/maximize/close
    # buttons in the title bar; F toggles borderless fullscreen ---
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    try:
        sw = ctypes.windll.user32.GetSystemMetrics(0)
        sh = ctypes.windll.user32.GetSystemMetrics(1)
        cv2.resizeWindow(WINDOW_TITLE, int(sw * 0.8), int(sh * 0.8))
    except Exception:
        cv2.resizeWindow(WINDOW_TITLE, 1280, 720)

    is_fullscreen = False

    def window_closed() -> bool:
        """True once the native ✕ title-bar button has closed the window."""
        try:
            return cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def toggle_fullscreen() -> bool:
        """Fullscreen (borderless) <-> windowed (resizable, ~80% screen)."""
        nonlocal is_fullscreen
        try:
            if is_fullscreen:
                cv2.setWindowProperty(
                    WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL
                )
                try:
                    sw = ctypes.windll.user32.GetSystemMetrics(0)
                    sh = ctypes.windll.user32.GetSystemMetrics(1)
                    cv2.resizeWindow(
                        WINDOW_TITLE, int(sw * 0.8), int(sh * 0.8)
                    )
                except Exception:
                    cv2.resizeWindow(WINDOW_TITLE, 1280, 720)
                is_fullscreen = False
            else:
                cv2.setWindowProperty(
                    WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                is_fullscreen = True
            return True
        except cv2.error:
            return False

    print("[AR Hand Filter] Running – press Q or ESC to quit.")
    print(
        "[AR Hand Filter] Make a frame with both hands (thumb + index of each); "
        "pinch or press 1-8/N/P to change filter."
    )
    print(
        "[AR Hand Filter] Native window buttons top-right: minimize, "
        "maximize, close (or press Q). F = fullscreen, M = minimize."
    )
    if len(available_cameras) > 1:
        print(
            f"[AR Hand Filter] {len(available_cameras)} cameras found "
            f"{available_cameras} – press C to switch."
        )

    try:
        while True:
            frame = camera.read()
            if frame is None:
                # Keep the window alive and try to recover the camera.
                read_failures += 1
                if read_failures % 45 == 0:
                    camera.release()
                    camera.open()
                cv2.imshow(WINDOW_TITLE, _placeholder(settings))
                key = cv2.waitKey(100) & 0xFF
                if key in (K_QUIT, 27) or window_closed():
                    break
                continue
            read_failures = 0

            fps_counter.tick()
            h, w = frame.shape[:2]

            # --- Hand tracking (RGB input for MediaPipe) ---
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.detect(frame_rgb)

            # --- Gesture: pinch (rising edge) -> next filter ---
            if gesture_detector.update(hands, w, h):
                new_filter = filter_bank.next()
                hud.notify(
                    f"Filter: {new_filter}", filter_bank.border_color(new_filter)
                )

            # --- Frame region: filter inside, raw feed outside ---
            frame_active = portal_processor.render(
                frame, hands, filter_bank.current_name
            )

            # --- Optional landmark debug view ---
            if show_landmarks:
                try:
                    frame = tracker.draw_landmarks(frame)
                except Exception:
                    pass

            # --- Virtual camera output (clean frame, no overlay) ---
            if vcam.is_active:
                vcam.send(frame)

            # --- Overlay ---
            hud.draw(
                frame,
                fps=fps_counter.fps,
                filter_name=filter_bank.current_name,
                filter_index=filter_bank.current_index,
                filter_count=filter_bank.count,
                frame_active=frame_active,
                accent=filter_bank.border_color(),
                show_fps=settings.show_fps,
            )

            # --- Screenshot flash ---
            if time.perf_counter() - screenshot_flash < 0.15:
                overlay = frame.copy()
                overlay[:] = (255, 255, 255)
                cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

            cv2.imshow(WINDOW_TITLE, frame)

            # --- Keyboard input ---
            key = cv2.waitKey(1) & 0xFF

            if window_closed():  # native ✕ title-bar button
                break

            if args.frames:
                frames_run += 1
                if frames_run >= args.frames:
                    break

            if key in (K_QUIT, 27):  # Q or ESC
                break
            elif key == K_NEXT:
                hud.notify(
                    f"Filter: {filter_bank.next()}", filter_bank.border_color()
                )
            elif key == K_PREV:
                hud.notify(
                    f"Filter: {filter_bank.prev()}", filter_bank.border_color()
                )
            elif key in FILTER_KEYS:
                name = filter_bank.select(FILTER_KEYS[key])
                hud.notify(f"Filter: {name}", filter_bank.border_color(name))
            elif key == K_LANDMARKS:
                show_landmarks = not show_landmarks
                hud.notify(f"Landmarks: {'ON' if show_landmarks else 'OFF'}")
            elif key == K_FULLSCREEN:
                if toggle_fullscreen():
                    hud.notify("Fullscreen" if is_fullscreen else "Windowed")
                else:
                    hud.notify("Window Toggle Failed")
            elif key == K_MINIMIZE:
                if _minimize_window(WINDOW_TITLE):
                    print("[AR Hand Filter] Minimized – restore from the taskbar.")
                else:
                    hud.notify("Minimize Failed")
            elif key == K_SCREENSHOT:
                try:
                    path = save_screenshot(frame, settings.screenshot_dir)
                    hud.notify("Screenshot Saved")
                    screenshot_flash = time.perf_counter()
                    print(f"[Screenshot] {path}")
                except Exception:
                    hud.notify("Screenshot Failed")
            elif key == K_RESET:
                show_landmarks = settings.show_landmarks
                filter_bank.select(0)
                portal_processor.reset()
                gesture_detector.reset()
                hud.notify("Reset")
            elif key == K_CAMERA:
                if len(available_cameras) > 1:
                    pos = (
                        available_cameras.index(camera.index) + 1
                    ) % len(available_cameras)
                    new_index = available_cameras[pos]
                    camera.switch_to(new_index)
                    if camera.index == new_index:
                        portal_processor.reset()
                        hud.notify(f"Camera: {new_index}")
                    else:
                        # switch_to() couldn't open new_index and fell back
                        # to the previous camera -- reflect what actually
                        # happened, and stop offering the broken index.
                        hud.notify(f"Camera {new_index} Failed - Reverted")
                        available_cameras.remove(new_index)
                else:
                    hud.notify("No Other Camera Found")
            elif key == K_VCAM:
                if vcam.is_active:
                    vcam.stop()
                    hud.notify("Virtual Cam: OFF")
                else:
                    error = vcam.start()
                    if error:
                        hud.notify("VCam Failed - See Console")
                        print(f"[VirtualCam] Could not start: {error}")
                        print(
                            "[VirtualCam] Install OBS Studio (or another\n"
                            "              pyvirtualcam backend) and try again."
                        )
                    else:
                        hud.notify("Virtual Cam: ON")

    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()
        camera.release()
        vcam.stop()
        cv2.destroyAllWindows()
        print("[AR Hand Filter] Goodbye.")


if __name__ == "__main__":
    main()
