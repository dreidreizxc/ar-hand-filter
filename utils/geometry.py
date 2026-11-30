"""Geometry helpers for AR Hand Filter."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Return Euclidean distance between two 2D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def clip_point(x: float, y: float, w: int, h: int) -> Tuple[int, int]:
    """Clamp a point inside the frame boundaries."""
    cx = int(max(0, min(x, w - 1)))
    cy = int(max(0, min(y, h - 1)))
    return cx, cy


def clip_polygon(points: List[Tuple[int, int]], w: int, h: int) -> List[Tuple[int, int]]:
    """Clip every vertex of a polygon to the frame."""
    return [clip_point(x, y, w, h) for x, y in points]


def polygon_area(pts: List[Tuple[int, int]]) -> float:
    """Compute the signed area of a polygon using the shoelace formula."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def sort_points_clockwise(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Sort points clockwise around their centroid."""
    if len(pts) < 3:
        return pts
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def convex_hull(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return the convex hull of a set of 2D points."""
    pts = np.array(points, dtype=np.float32)
    if len(pts) < 3:
        return points
    hull = cv2_convex_hull(pts)
    return [(int(h[0][0]), int(h[0][1])) for h in hull]


def cv2_convex_hull(points: np.ndarray) -> np.ndarray:
    """Simple convex hull using numpy cross products (no cv2 dependency here)."""
    points = sorted(points.tolist(), key=lambda p: (p[0], p[1]))
    if len(points) <= 1:
        return np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.array(hull, dtype=np.float32).reshape(-1, 1, 2)


def sort_for_quad(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    if len(pts) != 4:
        return sort_points_clockwise(pts)

    s = sorted(pts, key=lambda p: p[0] + p[1])       # top-left first
    tl, br = s[0], s[-1]
    tr_bl = sorted(s[1:-1], key=lambda p: p[1])
    tr, bl = tr_bl[0], tr_bl[1]
    return [tl, tr, br, bl]
