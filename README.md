# AR Hand Filter

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-0F9D58)
![100% Local](https://img.shields.io/badge/cloud-none%2C%20100%25%20local-brightgreen.svg)

A desktop webcam AR app: **make a frame with both hands and the selected
filter appears inside it** — everything outside the frame stays the normal
camera feed. TikTok-style hand-frame filters, running fully locally on
Windows.

```
   ┌────────────────────────────┐
   │  normal webcam feed       │
   │      ┌──────────┐         │
   │      │  FILTER  │  <- the quad between your two
   │      │  inside  │     thumbs + index fingertips
   │      └──────────┘         │
   │                     30 FPS │
   └────────────────────────────┘
```

## Quick start (Windows)

Double-click **`start.bat`**. That's it — on first run it creates the
virtual environment and installs dependencies automatically; afterwards it
just launches the app.

Manual equivalent:

```powershell
cd ar-hand-filter
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
```

The window opens **windowed** with the native minimize / maximize /
close buttons in the title bar (like any Windows app); press **F** for
fullscreen. Quit with **Q**, **ESC**, or the native **✕**.

Requirements: Python 3.10+, a webcam, and the bundled `hand_landmarker.task`
model (already in the repo root — no download needed). Dependencies:
`opencv-python`, `mediapipe>=1.0.0`, `numpy`, `pyvirtualcam` (optional,
only for the V key).

## How to use

1. Launch the app — you get a mirrored view of your webcam in a normal
   window (native minimize/maximize/close on top; **F** for fullscreen).
2. **Hold up both hands** and form an "L" with the thumb and index finger
   of each hand (thumb and index tips apart, like holding a picture frame).
3. When both pairs of fingertips are visible, a thin white outline
   appears connecting them — the filter renders **only inside** that region.
4. Move your hands: the frame follows, smoothed. Tilt/rotate it however
   you like; the geometry is orientation-independent. **Twist one hand**
   and the outline follows the twist, crossing itself into two lobes —
   two diamonds — instead of snapping or vanishing.
5. Lower a hand: the frame holds for a moment (grace period) and then the
   centered instruction returns.

If no frame is shown, the app tells you what to do ("Make a frame with
both hands") — there are no scanning animations, dashboards, or fake-AI
gadgets.

## Controls

| Input | Action |
|-------|--------|
| **Pinch** (thumb touches index) | Next filter (must be held 0.12 s + 0.6 s cooldown — a quick twist-past never fires, holding never cycles) |
| **1–8** | Jump directly to filter N |
| **N / P** | Next / previous filter |
| **S** | Save screenshot to `screenshots/` |
| **C** | Switch webcam (cycles detected cameras) |
| **H** | Toggle landmark debug overlay |
| **V** | Toggle virtual camera output (needs OBS Virtual Camera or similar) |
| **R** | Reset (filter, frame smoothing, gestures) |
| **F** | Toggle fullscreen ↔ windowed |
| **M** | Minimize window to the taskbar |
| **Q / ESC** | Quit (same as the native **✕** title-bar button) |

The HUD is deliberately minimal: a filter pill (bottom-left), a discreet
FPS readout (top-right), a centered hint only when there's no frame, and a
dim one-line shortcut reminder along the bottom.

## The 8 filters

| # | Name | Effect | Accent |
|---|------|--------|--------|
| 1 | Night Vision | Green phosphor low-light look | Green |
| 2 | Neon Glow | Edges re-lit as glowing neon tubes | Magenta |
| 3 | Cartoon | Cel-shaded posterization | Yellow |
| 4 | Thermal | Pseudocolour heat map | Orange-red |
| 5 | RGB Split | Chromatic channel offset | Cyan |
| 6 | Pixelate | Mosaic blocks | Violet |
| 7 | Black & White | Classic monochrome with a gentle contrast lift | White |
| 8 | Hologram | Icy cyan projection: scanlines, light band, ghost bleed-through | Cyan |

All filters live in `filters/filter_bank.py`. Add one with the
`@_register("Name")` decorator and a border colour — it joins the cycle
and HUD automatically. (The frame outline itself is always plain white,
1 px — the accent colour only styles HUD elements.)

## Architecture

```
ar-hand-filter/
├── main.py                  # App loop (camera -> tracking -> gestures ->
│                            #   frame geometry -> filter -> HUD -> window)
├── hand_landmarker.task     # MediaPipe model (bundled)
├── config/
│   └── settings.py          # Every tunable in one Settings dataclass
├── core/
│   ├── camera.py            # Webcam open/read/switch + auto-recovery
│   ├── hand_tracker.py      # MediaPipe Tasks HandLandmarker (2 hands)
│   ├── frame_geometry.py    # Hand->corner matching, EMA smoothing,
│   │                        #   fixed slot cycle -> twistable outline
│   ├── gesture_detector.py  # Pinch (scale-normalised, held edge, cooldown)
│   ├── portal_processor.py  # Region-limited compositing + thin white outline
│   └── virtual_camera.py    # Optional V-key output (pyvirtualcam)
├── filters/
│   └── filter_bank.py       # The 8 filters (registry pattern)
├── ui/
│   └── hud.py               # Minimal overlay: pill, FPS, hint, toasts
├── utils/                   # geometry, fps counter, screenshot
├── tests/                   # run_tests, render_preview, camera_smoke
├── start.bat                # Windows launch (bootstraps venv on first run)
└── stop.bat                 # Force-kill helper
```

Design notes:

- **Frame geometry** (`core/frame_geometry.py`): each frame, detected hands
  are matched to persistent slots by centroid proximity (so a
  detection-order swap can't flip the quad), the four corners (thumb tip +
  index tip of each hand) are smoothed with a time-corrected EMA
  (`smooth_tau = 0.07 s`), then ordered as the **fixed slot cycle**
  thumb0 → index0 → index1 → thumb1. The order never depends on the
  points' positions, so it cannot snap — and it lets the outline follow a
  twist all the way into a self-intersecting two-lobe bowtie (the "two
  diamonds" effect) instead of a convex hull silently refusing the twist.
  Geometry-driven orderings lose either way: angular sorting snaps the
  moment two corners line up mid-twist; a hull never crosses at all.
- **Thin white outline**: one 1 px white line (`portal_border_thickness`),
  no glow, no accent colour — it follows the polygon verbatim, so a
  twisted frame draws its crossing X for free.
- **Region-limited rendering**: the quad is filled into a mask and the
  filtered image is composited with `copyTo` — pixels outside the frame are
  byte-identical to the raw feed (asserted in tests).
- **Twist never blinks the frame out**: if the tracked quad momentarily
  fails the size culls (a hand twisted edge-on projects to a thin
  sliver), the last good quad is held for up to
  `degenerate_grace_ms = 700 ms` instead of disappearing, then released.
- **Grace period** (`hand_grace_ms = 500`): real hand detection blinks
  (measured on reference footage: runs of consecutive misses are common),
  so the last frame quad is held briefly instead of flickering off.
- **Gestures can't fight the frame**: pinch needs thumb+index *close*,
  frame formation keeps them *apart*. Twisting can bring the tips close
  in projection for a few frames, so a pinch must be **held**
  (`pinch_hold = 0.12 s`, plus a stricter `pinch_ratio = 0.35`) before it
  fires — transient crossings are ignored.

## What changed from the original portal demo, and why

The original repo was a portal/gesture demo. It was reshaped into the
two-hand frame app above. Kept as-is because they work well: `camera.py`,
`hand_tracker.py` (MediaPipe Tasks API), FPS/screenshot/geometry utils,
`virtual_camera.py`, the settings-dataclass pattern, the filter registry,
region-mask compositing, window management, start/stop scripts.

Removed or replaced:

- **Flick gesture** (previous/next filter): jitter-prone and its fast wrist
  motion interfered with positioning the frame. Pinch + keys cover it.
- **Bowtie/twisting portal**: the original fixed corner order keyed off
  MediaPipe's detection order, so a reorder mid-frame scrambled the quad;
  it was replaced by a convex hull — stable, but it silently *refused* to
  twist. Now corners are matched to persistent hand slots first, so the
  fixed cycle is safe again and the bowtie is a feature: twist a hand and
  the outline deforms continuously into two lobes. The single-hand
  fingertip-hull "portal" is gone too — the spec is a two-hand frame only.
- **The old 10 filters** replaced by the specified set (Glitch evolved
  into RGB Split; Swirl was later dropped and Black & White + Hologram
  added — 8 in total).
- **Dead settings**: `fist_threshold`, `show_hud`, flick thresholds.
- **Pinch firing every 0.5 s while held** (it cycled filters repeatedly
  if you held the pinch) → rising edge + 0.6 s cooldown.

## Testing

```powershell
.\venv\Scripts\python.exe tests\run_tests.py        # unit + pipeline tests
.\venv\Scripts\python.exe tests\render_preview.py   # synthetic visual frames -> tests/output/
.\venv\Scripts\python.exe tests\camera_smoke.py     # real webcam + tracker throughput
.\venv\Scripts\python.exe main.py --frames 150      # run the real app for 150 frames, then exit
```

What was actually run and passed (all exit code 0):

- **`tests/run_tests.py`** — 111 assertions across five modules:
  - `test_filters.py`: the registry holds exactly the 8 specified filters
    in order; every filter preserves shape/dtype, visibly changes a
    structured test image, doesn't produce a black frame, and has a border
    colour. Writes `tests/output/filters_grid.png`.
  - `test_frame_geometry.py`: reference two-hand pose → correct quad;
    rotations every 15° still yield a valid simple quad; single hand → no
    frame; grace period holds then releases; jitter is damped by smoothing;
    hand detection-order swaps don't flip the frame. **Twist suite**: one
    hand's tips orbit its palm through 360° while the frame must never
    disappear and no vertex may jump (a snapping ordering would show up as
    a large per-frame displacement); the outline must be a plain rectangle
    at rest and a genuine crossed two-lobe shape at 180° — plus direct
    ordering checks (pure permutation, swapped slots still simple, crossing
    transition moves vertices by only the slide).
  - `test_gestures.py`: pinch is scale-invariant (works near/far); fires
    once per pinch after being held (`pinch_hold`) with cooldown enforced;
    **transient thumb/index crossings (a twisting hand) never fire**; a
    frame-forming pose never triggers it; simultaneous pinches count once.
  - `test_portal.py`: the frame does not blink out when the quad goes
    edge-on (sliver) — the last good quad is bridged — the bridge expires
    after `degenerate_grace_ms`, hands leaving never resurrects a stale
    frame, and hands returning recovers cleanly. A **twisted (crossed)
    frame renders both lobes filtered**, the gap between them untouched,
    and the outline is white and 1–3 px thin.
  - `test_hud.py`: the overlay draws the filter indicator bottom-left,
    the FPS readout in the top-right corner, the shortcut line along the
    bottom, and the hint appears only while there is no frame — plus a
    regression guard that the window-button API stays gone.
- **`tests/render_preview.py`** — synthetic frames + synthetic landmarks
  through the real `PortalProcessor`/`FilterBank`/`HUD`: for all 8 filters
  the region activates, pixels outside the quad stay byte-identical, and
  the inside visibly changes. Output PNGs in `tests/output/`.
- **`tests/camera_smoke.py`** — real webcam through the app's own Camera +
  HandTracker: 90 frames at ~20–30 FPS (capture + MediaPipe detection),
  camera frame saved.
- **`main.py --frames 60`** — the actual app loop starts (windowed,
  native title bar), renders, and exits cleanly (code 0).
- **Native window buttons (live)** — verified against a real Win32
  window: the title bar carries the standard minimize / maximize / close
  buttons at startup, minimize iconizes and restores, maximize enlarges
  the window, and the native **✕** (WM_CLOSE) exits the app with code 0.
  **F** toggles fullscreen ↔ windowed and **M** minimizes to the taskbar.

Two real bugs were caught by these tests and fixed: `_safe_roi` could
change a filter's output shape (breaking the composite contract), and
Pixelate's block size was too small to be visible on smooth regions.

## Limitations (honest list)

- **A human has not physically performed the two-hand frame gesture — or
  the twist — in front of this build.** Hand detection itself was verified
  on real webcam/video frames (1–2 hands detected), and the geometry/gesture
  logic is verified synthetically (including a full 360° twist and the
  two-lobe crossing, with rendered preview images), but the *feel* of
  forming, moving and twisting the frame with your own hands needs a person
  to try it. Detection is
  intermittent on real footage — the 500 ms grace period exists for this,
  but if the hint flickers while you hold a steady frame, raise
  `hand_grace_ms` in `config/settings.py`.
- No video recording — screenshots only (old code had none either).
- The frame is 2D (screen-space quad); there is no depth.
- Virtual camera (V) needs a system backend such as OBS Virtual Camera.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Cannot open webcam" | Close other apps using the camera (Teams/browsers), check OS camera permissions. The app auto-falls-back to any detected camera and keeps showing a "Waiting for camera…" window (auto-retries every ~45 failed reads) instead of dying. |
| `mediapipe` import errors | Need `mediapipe>=1.0.0` and Python 3.10+; recreate the venv |
| "HandLandmarker failed to load" | `hand_landmarker.task` must be in the project root |
| No frame appears | Good lighting; both thumb+index tips of both hands visible and apart; see the on-screen hint |
| Frame jumps or vanishes while twisting a hand | Should not happen (fixed slot cycle + degenerate bridge). If it still does on your camera, raise `degenerate_grace_ms` and/or `hand_grace_ms` in `config/settings.py` |
| Low FPS | `max_detection_dim` (default 640) in `settings.py` is the main lever; your webcam's own FPS cap is the floor |
| Pinch changes filters too rarely/often | Tune `pinch_ratio` (default 0.35), `pinch_hold` (default 0.12 s — raise it if a hand *twisting* still switches filters) and `pinch_cooldown` (default 0.6 s) |
| V key: "VCam Failed" | Install [OBS Studio](https://obsproject.com/) (registers a virtual camera system-wide) |

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- [MediaPipe](https://ai.google.dev/edge/mediapipe) — hand tracking
- [OpenCV](https://opencv.org/) — image processing and rendering
- [NumPy](https://numpy.org/) — array math
