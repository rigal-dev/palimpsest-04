"""Convert 2D binary anatomical masks into smooth, compact cubic-Bezier SVG path strings
matching Palimpsest 02's 0.5px hairline aesthetic."""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours, approximate_polygon


def _fmt(v):
    s = f"{v:.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    return "0" if s == "-0" else s


def _poly_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _poly_length(pts, closed=True):
    d = np.diff(pts, axis=0)
    length = float(np.sum(np.hypot(d[:, 0], d[:, 1])))
    if closed and len(pts) > 2:
        length += float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]))
    return length


def _resample_closed(pts, step):
    """Uniformly resample a closed polygon by arc length."""
    ring = np.vstack([pts, pts[0:1]])
    d = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = cum[-1]
    if total < step * 3:
        return pts
    n = max(6, int(round(total / step)))
    s = np.linspace(0.0, total, n, endpoint=False)
    rx = np.interp(s, cum, ring[:, 0])
    ry = np.interp(s, cum, ring[:, 1])
    return np.column_stack([rx, ry])


def points_to_cubic_svg(pts, closed=True, tension=1.0 / 6.0):
    """Convert an (N, 2) array of (x, y) points to a smooth Catmull-Rom cubic Bezier SVG path."""
    n = len(pts)
    if n < 3:
        return ""
    parts = [f"M{_fmt(pts[0, 0])},{_fmt(pts[0, 1])}"]
    if closed:
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            c1 = p1 + (p2 - p0) * tension
            c2 = p2 - (p3 - p1) * tension
            parts.append(
                f"C{_fmt(c1[0])},{_fmt(c1[1])} {_fmt(c2[0])},{_fmt(c2[1])} {_fmt(p2[0])},{_fmt(p2[1])}"
            )
        parts.append("Z")
    else:
        for i in range(n - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(n - 1, i + 2)]
            c1 = p1 + (p2 - p0) * tension
            c2 = p2 - (p3 - p1) * tension
            parts.append(
                f"C{_fmt(c1[0])},{_fmt(c1[1])} {_fmt(c2[0])},{_fmt(c2[1])} {_fmt(p2[0])},{_fmt(p2[1])}"
            )
    return "".join(parts)


def mask_to_svg_path(
    mask,
    transform_fn,
    sigma=1.0,
    min_area=18.0,
    min_length=16.0,
    simplify_tol=1.0,
    resample_step=None,
    max_contours=None,
):
    """Extract smooth cubic-Bezier SVG path(s) from a 2D boolean/float mask.

    transform_fn(x_px, y_px) -> (x_logical, y_logical) maps image pixel coords to logical canvas coords.
    """
    if mask is None or not np.any(mask):
        return ""
    padded = np.pad(mask.astype(np.float32), 2, mode="constant", constant_values=0.0)
    if sigma > 0:
        padded = gaussian_filter(padded, sigma=sigma)

    raw_contours = find_contours(padded, 0.5)
    cleaned = []
    for c in raw_contours:
        # find_contours returns (row=y, col=x); remove 2px padding
        xy = np.column_stack([c[:, 1] - 2.0, c[:, 0] - 2.0])
        # Drop duplicate closing vertex if present
        if len(xy) > 2 and np.hypot(xy[0, 0] - xy[-1, 0], xy[0, 1] - xy[-1, 1]) < 1e-3:
            xy = xy[:-1]
        if len(xy) < 4:
            continue
        area = _poly_area(xy)
        length = _poly_length(xy, closed=True)
        if area < min_area or length < min_length:
            continue
        cleaned.append((area, xy))

    cleaned.sort(key=lambda t: -t[0])
    if max_contours is not None:
        cleaned = cleaned[:max_contours]

    paths = []
    for _, xy in cleaned:
        if resample_step is not None:
            xy = _resample_closed(xy, resample_step)
        if simplify_tol and simplify_tol > 0:
            # Approximate closed polygon cleanly
            ring = np.vstack([xy, xy[0:1]])
            simp = approximate_polygon(ring, tolerance=simplify_tol)
            if len(simp) > 3:
                xy = simp[:-1]
        if len(xy) < 3:
            continue
        lx, ly = transform_fn(xy[:, 0], xy[:, 1])
        pts = np.column_stack([lx, ly])
        p = points_to_cubic_svg(pts, closed=True)
        if p:
            paths.append(p)
    return "".join(paths)
