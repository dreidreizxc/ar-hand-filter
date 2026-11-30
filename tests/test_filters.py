"""Filter bank tests: every filter preserves shape/dtype, produces a
visible result, handles tiny regions, and the cycle/select API works.
Saves a labelled contact sheet to tests/output/filters_grid.png for
visual inspection.
"""

from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from filters.filter_bank import FilterBank, _FILTERS  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "output"

EXPECTED = [
    "Night Vision",
    "Neon Glow",
    "Cartoon",
    "Thermal",
    "RGB Split",
    "Pixelate",
    "Black & White",
    "Hologram",
]


def _scene(w: int = 320, h: int = 240) -> np.ndarray:
    """A structured test image (gradient + shapes + high-frequency patch
    + text): filters must visibly change it, which flat gradients or
    noise alone cannot prove."""
    xs = np.linspace(0, 255, w, dtype=np.uint8)
    grad = np.tile(xs, (h, 1))
    img = cv2.merge([grad, np.full_like(grad, 120), 255 - grad])
    cv2.circle(img, (w // 3, h // 2), min(w, h) // 4, (40, 220, 255), -1, cv2.LINE_AA)
    cv2.rectangle(
        img, (w // 2, h // 4), (w - 20, h - 20), (200, 90, 40), -1, cv2.LINE_AA
    )
    # 8 px checkerboard: high-frequency content that pixelate must alter
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    x0, y0 = 20, h - 90
    patch = img[y0 : y0 + 70, x0 : x0 + 140]
    ch, cw = patch.shape[:2]
    mask = (checker[y0 : y0 + ch, x0 : x0 + cw] > 0).astype(bool)
    patch[mask] = 255 - patch[mask]
    img[y0 : y0 + ch, x0 : x0 + cw] = patch
    cv2.putText(
        img, "TEST", (18, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
    )
    return img


def run() -> int:
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"  {detail}"))
        if not ok:
            failures += 1

    bank = FilterBank()

    # --- registry ---
    check("filter set matches spec", bank.names == EXPECTED, str(bank.names))
    check("count is 8", bank.count == 8, str(bank.count))
    cycled = [bank.current_name]
    for _ in range(bank.count - 1):
        cycled.append(bank.next())
    check("cycle visits every filter", sorted(cycled) == sorted(EXPECTED), str(cycled))
    check("cycle wraps to start", bank.next() == EXPECTED[0])
    check("prev wraps backwards", bank.prev() == EXPECTED[-1])
    bank.select(3)
    check("select(3) -> Thermal", bank.current_name == "Thermal", bank.current_name)
    bank.select(99)
    check("select out-of-range ignored", bank.current_name == "Thermal")
    bank.select(0)
    check("Swirl is gone", "Swirl" not in bank.names, str(bank.names))

    # --- per-filter behaviour at a normal size ---
    base = _scene()
    for name in EXPECTED:
        out = bank.apply(base.copy(), name)
        check(
            f"{name}: shape/dtype preserved",
            out.shape == base.shape and out.dtype == np.uint8,
            f"shape={out.shape} dtype={out.dtype}",
        )
        diff = int(np.mean(np.abs(out.astype(np.int16) - base.astype(np.int16))))
        check(f"{name}: visibly changes the image", diff > 2, f"mean abs diff={diff}")
        check(f"{name}: not a black frame", int(out.max()) > 30, f"max={out.max()}")
        color = bank.border_color(name)
        check(
            f"{name}: has a border colour",
            isinstance(color, tuple) and len(color) == 3,
            str(color),
        )

    # --- tiny regions (a barely-visible frame must not crash) ---
    for name in EXPECTED:
        tiny = np.full((3, 5, 3), 90, dtype=np.uint8)
        out = bank.apply(tiny.copy(), name)
        check(
            f"{name}: survives a tiny region",
            out.shape == tiny.shape and out.dtype == np.uint8,
            f"shape={out.shape}",
        )

    # --- unknown name falls back to the input ---
    passthrough = bank.apply(base.copy(), "Does Not Exist")
    check("unknown filter returns input", np.array_equal(passthrough, base))

    # --- contact sheet for visual review ---
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cell_w, cell_h = 320, 240
        cols, rows = 2, 4
        sheet = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        src = _scene(cell_w, cell_h)
        for i, name in enumerate(EXPECTED):
            tile = bank.apply(src.copy(), name)
            y, x = (i // cols) * cell_h, (i % cols) * cell_w
            sheet[y : y + cell_h, x : x + cell_w] = tile
            label = f"{i + 1}. {name}"
            cv2.rectangle(sheet, (x + 6, y + 6), (x + 16 + 13 * len(label), y + 34), (0, 0, 0), -1)
            cv2.putText(
                sheet, label, (x + 12, y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
        path = OUT_DIR / "filters_grid.png"
        cv2.imwrite(str(path), sheet)
        print(f"       contact sheet -> {path}")
    except Exception as exc:  # visual output is a convenience, not a contract
        print(f"       (contact sheet skipped: {exc})")

    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
