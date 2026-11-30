"""Visual filter bank — the eight effects of the hand-frame filter app.

Each filter is a function ``roi(BGR uint8) -> BGR uint8`` with the same
shape as its input, registered with ``@_register(name, border_color)``.
Adding a new filter is one function + one decorator: the cycle, the
number keys and the HUD indicator all pick it up automatically.

Heavy per-size lookups (vignette masks, neon colour ramps) are cached
per region size and bounded, so a filter costs its pixel work only —
not its setup — on every frame.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

FilterFunc = Callable[[np.ndarray], np.ndarray]
_FILTERS: Dict[str, FilterFunc] = {}
_BORDER_COLORS: Dict[str, Tuple[int, int, int]] = {}
_DEFAULT_BORDER_COLOR = (200, 230, 255)  # pale ice-blue fallback


def _register(
    name: str, border: Tuple[int, int, int]
) -> Callable[[FilterFunc], FilterFunc]:
    """Register a filter and its frame-outline colour (BGR)."""

    def decorator(fn: FilterFunc) -> FilterFunc:
        _FILTERS[name] = fn
        _BORDER_COLORS[name] = border
        return fn

    return decorator


def _safe_roi(roi: np.ndarray, min_dim: int = 4) -> np.ndarray:
    """Guarantee a usable minimum size so tiny quads don't crash filters."""
    h, w = roi.shape[:2]
    if h < min_dim or w < min_dim:
        return cv2.resize(
            roi, (max(min_dim, w), max(min_dim, h)), interpolation=cv2.INTER_LINEAR
        )
    return roi


def _bounded(cache: dict) -> None:
    """Keep the per-size caches small: ROI size changes as the frame moves."""
    if len(cache) > 24:
        cache.clear()


# ---------------------------------------------------------------------------
# Shared per-size lookups
# ---------------------------------------------------------------------------

_VIGNETTE_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _vignette_mask(w: int, h: int, strength: float = 0.55) -> np.ndarray:
    """Darkens the edges of the region (float32, broadcastable over channels)."""
    key = (w, h)
    mask = _VIGNETTE_CACHE.get(key)
    if mask is None:
        _bounded(_VIGNETTE_CACHE)
        xs, ys = np.meshgrid(
            np.linspace(-1.0, 1.0, w, dtype=np.float32),
            np.linspace(-1.0, 1.0, h, dtype=np.float32),
        )
        r = np.sqrt(xs * xs + ys * ys)
        fall = np.clip((r - 0.45) / 0.95, 0.0, 1.0)
        mask = (1.0 - strength * fall).astype(np.float32)
        _VIGNETTE_CACHE[key] = mask
    return mask


_NEON_RAMP_CACHE: Dict[int, np.ndarray] = {}


def _neon_ramp(w: int) -> np.ndarray:
    """(w, 3) BGR colour ramp: cyan on the left, magenta on the right."""
    ramp = _NEON_RAMP_CACHE.get(w)
    if ramp is None:
        _bounded(_NEON_RAMP_CACHE)
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)
        cyan = np.array([255.0, 255.0, 90.0], dtype=np.float32)   # BGR
        magenta = np.array([255.0, 80.0, 220.0], dtype=np.float32)  # BGR
        ramp = cyan[None, :] * (1.0 - t)[:, None] + magenta[None, :] * t[:, None]
        _NEON_RAMP_CACHE[w] = ramp
    return ramp


_GRAIN_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _grain(h: int, w: int) -> np.ndarray:
    """Static fine grain (cached): film-sensor texture with zero per-frame cost."""
    key = (h, w)
    noise = _GRAIN_CACHE.get(key)
    if noise is None:
        _bounded(_GRAIN_CACHE)
        noise = np.random.default_rng(7).normal(0.0, 5.0, (h, w)).astype(np.float32)
        _GRAIN_CACHE[key] = noise
    return noise


def _shift_channel(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift a channel and replicate the edge pixel into the vacated strip
    (no wrap-around seam, unlike np.roll)."""
    if dx == 0 and dy == 0:
        return img
    out = np.roll(img, (dy, dx), axis=(0, 1))
    h, w = out.shape[:2]
    if dx > 0:
        out[:, :dx] = out[:, dx : dx + 1]
    elif dx < 0:
        out[:, dx:] = out[:, dx - 1 : dx]
    if dy > 0:
        out[:dy, :] = out[dy : dy + 1, :]
    elif dy < 0:
        out[dy:, :] = out[dy - 1 : dy, :]
    return out


# ---------------------------------------------------------------------------
# The eight filters
# ---------------------------------------------------------------------------


@_register("Night Vision", (90, 255, 130))
def night_vision(roi: np.ndarray) -> np.ndarray:
    """Green-phosphor night vision: brightened grayscale, green tint,
    vignette and fine sensor grain."""
    roi = _safe_roi(roi)
    h, w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.convertScaleAbs(gray, alpha=1.35, beta=6)  # lift dark scenes
    tint = np.array([0.35, 1.0, 0.55], dtype=np.float32)  # B, G, R phosphor
    out = gray.astype(np.float32)[..., None] * tint[None, None, :]
    out *= _vignette_mask(w, h, 0.55)[..., None]
    out += _grain(h, w)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


@_register("Neon Glow", (255, 120, 255))
def neon_glow(roi: np.ndarray) -> np.ndarray:
    """Edges extracted and re-lit as glowing neon tubes over a dimmed
    image: cyan on the left of the region fading to magenta on the right.

    The source is denoised (3x3 blur) before Canny so sensor grain and
    fine texture don't turn into neon fuzz — clean contours glow, noise
    does not."""
    roi = _safe_roi(roi)
    h, w = roi.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    halo = cv2.GaussianBlur(edges, (0, 0), sigmaX=max(w, h) / 160.0 + 2.0)
    signal = np.clip(edges + halo * 0.9, 0.0, 1.0)
    neon = signal[..., None] * _neon_ramp(w)[None, :, :]
    out = roi.astype(np.float32) * 0.15 + neon
    return np.clip(out, 0, 255).astype(np.uint8)


@_register("Cartoon", (70, 210, 255))
def cartoon(roi: np.ndarray) -> np.ndarray:
    """Cel-shaded look: posterised flat colours, bilateral-smoothed, with
    a bold ink outline from an adaptive threshold."""
    roi = _safe_roi(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4
    )
    step = 36  # posterise to 7 levels per channel
    color = ((roi.astype(np.uint16) // step) * step).astype(np.uint8)
    color = cv2.bilateralFilter(color, 9, 250, 250)
    color = cv2.bilateralFilter(color, 7, 150, 150)
    return cv2.bitwise_and(color, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


@_register("Thermal", (0, 90, 255))
def thermal(roi: np.ndarray) -> np.ndarray:
    """Classic thermal camera look: smoothed luminance through the JET
    colour map (blue -> cyan -> yellow -> red)."""
    roi = _safe_roi(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


@_register("RGB Split", (140, 20, 255))
def rgb_split(roi: np.ndarray) -> np.ndarray:
    """Chromatic aberration: red shifted one way, blue the other, green
    anchored (edge-replicated so no seam appears inside the frame)."""
    roi = _safe_roi(roi)
    h, w = roi.shape[:2]
    shift = max(w // 24, 2)
    b, g, r = cv2.split(roi)
    r = _shift_channel(r, shift, 0)
    b = _shift_channel(b, -shift, 0)
    return cv2.merge([b, g, r])


@_register("Pixelate", (210, 80, 150))
def pixelate(roi: np.ndarray) -> np.ndarray:
    """Mosaic blocks sized relative to the region so it reads the same
    at any frame size."""
    roi = _safe_roi(roi, min_dim=9)
    h, w = roi.shape[:2]
    block = max(10, min(h, w) // 24)
    small = cv2.resize(
        roi,
        (max(w // block, 1), max(h // block, 1)),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


@_register("Black & White", (255, 255, 255))
def black_and_white(roi: np.ndarray) -> np.ndarray:
    """Classic monochrome: luminance with a gentle contrast lift so it
    reads as a deliberate B&W look, not a desaturated frame."""
    roi = _safe_roi(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=-16)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@_register("Hologram", (255, 230, 90))
def hologram(roi: np.ndarray) -> np.ndarray:
    """Translucent projector look: icy cyan-blue monochrome with boosted
    contrast, horizontal scanlines and a soft light band, with a hint of
    the original feed bleeding through like a ghost."""
    roi = _safe_roi(roi)
    h, w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = np.clip((gray - 32.0) * 1.45, 0.0, 255.0)
    tint = np.array([1.0, 0.9, 0.35], dtype=np.float32)  # BGR: icy cyan
    out = gray[..., None] * tint[None, None, :]
    # Horizontal scanlines: every 4th row dimmed.
    rows = np.arange(h)
    out *= np.where(rows % 4 == 3, 0.55, 1.0).astype(np.float32)[:, None, None]
    # Soft static light band across the middle (projector shimmer).
    band = np.exp(-(((rows - h * 0.45) / max(h * 0.10, 1.0)) ** 2))
    out += (band * 26.0)[:, None, None]
    # Ghost blend: part of the raw feed shows through the projection.
    out = out * 0.88 + roi.astype(np.float32) * 0.12
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Selection state
# ---------------------------------------------------------------------------


class FilterBank:
    """Cycle/select/apply the registered filters."""

    def __init__(self, start: int = 0) -> None:
        self._names: List[str] = list(_FILTERS.keys())
        if not self._names:
            raise RuntimeError("No filters registered")
        self._index = start % len(self._names)

    @property
    def names(self) -> List[str]:
        return list(self._names)

    @property
    def count(self) -> int:
        return len(self._names)

    @property
    def current_name(self) -> str:
        return self._names[self._index]

    @property
    def current_index(self) -> int:
        return self._index

    def next(self) -> str:
        self._index = (self._index + 1) % len(self._names)
        return self.current_name

    def prev(self) -> str:
        self._index = (self._index - 1) % len(self._names)
        return self.current_name

    def select(self, index: int) -> str:
        """Jump straight to a filter (number keys); ignores out-of-range."""
        if 0 <= index < len(self._names):
            self._index = index
        return self.current_name

    def apply(self, roi: np.ndarray, name: str = None) -> np.ndarray:
        """Apply a filter, guaranteeing the composite contract: same shape
        and dtype as the input, never raising — the frame loop must not
        die because of a filter edge case (tiny regions, degenerate
        kernels, etc.)."""
        fn = _FILTERS.get(name or self.current_name)
        if fn is None:
            return roi
        try:
            out = fn(roi)
        except Exception:
            return roi
        if out is None or not isinstance(out, np.ndarray):
            return roi
        if out.shape != roi.shape:
            if out.ndim != roi.ndim or out.shape[2] != roi.shape[2]:
                return roi
            out = cv2.resize(
                out, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        if out.dtype != roi.dtype:
            out = out.astype(roi.dtype)
        return out

    def border_color(self, name: str = None) -> Tuple[int, int, int]:
        return _BORDER_COLORS.get(
            name or self.current_name, _DEFAULT_BORDER_COLOR
        )
