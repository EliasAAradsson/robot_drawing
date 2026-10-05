#!/usr/bin/env python3
"""
Robot Drawing PoC (v2: simple shapes + portraits)
-------------------------------------------------
Image -> [extractor] -> Paths -> simplify -> order -> resample -> mm -> CSV/RAPID/SVG

The interface between stages is the `Paths` type:

    Paths = list of (N, 2) float arrays, pixel coordinates (x right, y down).
    Each array is ONE continuous pen-down stroke. Pen-up moves happen between arrays.

Everything after the extractor (simplify / order / resample / mm / export) is
shared. To add a new extraction method, write `extract_xxx(gray, args) -> Paths`
and register it in EXTRACTORS.

Extractors:
    contour   outlines of filled black/white shapes (the original behaviour)
    centerline  single line down the middle of thin strokes (line drawings)
    portrait  tone-aware line extraction (DoG edges) + optional hatching

Dependencies:
    pip install opencv-python numpy matplotlib scikit-image

Usage:
    python robot_drawing_poc.py shape.png --mode contour
    python robot_drawing_poc.py sketch.png --mode centerline
    python robot_drawing_poc.py face.jpg --mode portrait
    python robot_drawing_poc.py face.jpg --mode portrait --detail 1.2 --edge-threshold 0.03 --hatch
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_gray(filename, max_size=1200):
    img = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {filename}")

    # Work at a bounded resolution: keeps skeleton tracing fast and makes
    # pixel-based parameters (sigma, min-length) behave consistently.
    h, w = img.shape
    scale = max_size / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def binarize(gray, invert=False):
    """Foreground (the thing to draw) = white on black."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not invert and np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
    elif invert:
        binary = cv2.bitwise_not(binary)
    return binary


# ---------------------------------------------------------------------------
# Extractor 1: contours (original behaviour)
# ---------------------------------------------------------------------------

def extract_contour(gray, args):
    binary = binarize(gray, args.invert)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    paths = []
    for c in contours:
        if cv2.contourArea(c) < args.min_area:
            continue
        pts = c[:, 0, :].astype(float)
        if len(pts) >= 2:
            pts = np.vstack([pts, pts[:1]])  # close the loop explicitly
            paths.append(pts)
    return paths


# ---------------------------------------------------------------------------
# Skeleton -> polylines (shared by centerline and portrait)
# ---------------------------------------------------------------------------

def skeletonize(mask):
    """mask: uint8 0/255 -> bool skeleton, 1px wide."""
    try:
        return cv2.ximgproc.thinning(mask) > 0  # needs opencv-contrib
    except AttributeError:
        from skimage.morphology import skeletonize as sk
        return sk(mask > 0)


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(skel):
    """Walk a 1px skeleton and return a list of (N,2) polylines (x, y).

    Strokes are split at junctions and endpoints; `join_paths` can re-link
    them later.
    """
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    pix = set(zip(ys.tolist(), xs.tolist()))

    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy, dx in _NB if (y + dy, x + dx) in pix]

    deg = {p: len(nbrs(p)) for p in pix}
    nodes = {p for p, d in deg.items() if d != 2}
    seen = set()  # visited undirected edges
    paths = []

    def edge(a, b):
        return (a, b) if a < b else (b, a)

    def walk(start, nxt):
        path = [start, nxt]
        seen.add(edge(start, nxt))
        prev, cur = start, nxt
        while cur not in nodes:
            options = [n for n in nbrs(cur) if n != prev and edge(cur, n) not in seen]
            if not options:
                break
            # prefer 4-connected neighbours (straighter path)
            options.sort(key=lambda n: abs(n[0] - cur[0]) + abs(n[1] - cur[1]))
            n = options[0]
            seen.add(edge(cur, n))
            path.append(n)
            prev, cur = cur, n
            if cur == start:
                break
        return path

    for node in nodes:
        for n in nbrs(node):
            if edge(node, n) not in seen:
                paths.append(walk(node, n))

    # Pure loops (no endpoints/junctions)
    for p in pix:
        for n in nbrs(p):
            if edge(p, n) not in seen:
                paths.append(walk(p, n))

    return [np.array([(x, y) for y, x in p], dtype=float) for p in paths if len(p) >= 2]


def path_length(p):
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


# ---------------------------------------------------------------------------
# Extractor 2: centerline (thin-stroke line art)
# ---------------------------------------------------------------------------

def extract_centerline(gray, args):
    mask = binarize(gray, args.invert)
    return trace_skeleton(skeletonize(mask))


# ---------------------------------------------------------------------------
# Extractor 3: portrait
# ---------------------------------------------------------------------------

def edge_mask_dog(gray, detail, edge_threshold, contrast, k=1.6):
    """Sketch-like line mask (255 = ink) using Difference of Gaussians.

    Dark lines/edges produce a negative DoG response; thresholding it gives
    stroke-like bands that are then thinned to centerlines.

    detail          Gaussian sigma in px. SMALL = fine detail (hair, pores), LARGE = only bold features.
    edge_threshold  Higher = fewer lines.
    contrast        CLAHE clip limit, 0 disables. Helps flat/low-contrast photos.
    """
    if contrast > 0:
        gray = cv2.createCLAHE(clipLimit=contrast, tileGridSize=(8, 8)).apply(gray)
    f = gray.astype(np.float32) / 255.0

    # BORDER_REPLICATE avoids fake lines along the image frame
    a = cv2.GaussianBlur(f, (0, 0), detail, borderType=cv2.BORDER_REPLICATE)
    b = cv2.GaussianBlur(f, (0, 0), detail * k, borderType=cv2.BORDER_REPLICATE)
    return ((a - b) < -edge_threshold).astype(np.uint8) * 255


def remove_small_blobs(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep


def hatch_dark_regions(gray, spacing, threshold, angle_deg, blur=3.0, min_segment=4.0):
    """Straight pen strokes filling regions darker than `threshold` (0-255).

    Rotate the mask so hatch lines become image rows, collect the horizontal runs
    inside the mask, rotate the run endpoints back. Output are already vector strokes.
    """
    g = cv2.GaussianBlur(gray, (0, 0), blur)
    dark = (g < threshold).astype(np.uint8) * 255
    h, w = dark.shape
    center = (w / 2.0, h / 2.0)

    # Enlarge canvas so rotation doesn't clip the corners
    diag = int(np.ceil(np.hypot(h, w)))
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    M[0, 2] += (diag - w) / 2.0
    M[1, 2] += (diag - h) / 2.0
    rot = cv2.warpAffine(dark, M, (diag, diag), flags=cv2.INTER_NEAREST)
    Minv = cv2.invertAffineTransform(M)

    strokes = []
    for y in np.arange(0, diag, spacing):
        row = rot[int(y)] > 0
        if not row.any():
            continue
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.nonzero(edges == 1)[0]
        ends = np.nonzero(edges == -1)[0] - 1
        for s, e in zip(starts, ends):
            if e - s < min_segment:
                continue
            seg = np.array([[s, y], [e, y]], dtype=np.float32)
            back = (Minv[:, :2] @ seg.T).T + Minv[:, 2]
            strokes.append(back.astype(float))
    return strokes


def extract_portrait(gray, args):
    ink = edge_mask_dog(gray, args.detail, args.edge_threshold, args.contrast)
    ink = remove_small_blobs(ink, args.min_blob)
    paths = trace_skeleton(skeletonize(ink))

    if args.hatch:
        paths += hatch_dark_regions(gray, args.hatch_spacing, args.hatch_threshold, 45.0)
        if args.cross_hatch:
            paths += hatch_dark_regions(gray, args.hatch_spacing, args.cross_hatch_threshold, -45.0)
    return paths


EXTRACTORS = {
    "contour": extract_contour,
    "centerline": extract_centerline,
    "portrait": extract_portrait,
}


# ---------------------------------------------------------------------------
# Shared path post-processing
# ---------------------------------------------------------------------------

def simplify_path(points, epsilon):
    if len(points) < 3 or epsilon <= 0:
        return points

    # A path whose last point equals its first is a closed loop. approxPolyDP in
    # open mode mishandles identical endpoints (it drops the closing segment),
    # so simplify it as a closed polygon and re-append the start point.
    if len(points) > 3 and np.allclose(points[0], points[-1]):
        contour = points[:-1].astype(np.float32).reshape((-1, 1, 2))
        simp = cv2.approxPolyDP(contour, epsilon, closed=True)[:, 0, :].astype(float)
        return np.vstack([simp, simp[:1]])

    contour = points.astype(np.float32).reshape((-1, 1, 2))
    return cv2.approxPolyDP(contour, epsilon, closed=False)[:, 0, :].astype(float)


def order_and_join(paths, join_tol):
    """Greedy nearest-neighbour ordering to cut pen-up travel.

    Strokes may be reversed. If the next stroke starts within `join_tol` px of
    the current end, they are merged into one pen-down stroke (this repairs the
    breaks that skeleton tracing makes at junctions).
    """
    if not paths:
        return []
    remaining = [p for p in paths]
    current = remaining.pop(0)
    out = []
    pos = current[-1]

    while remaining:
        starts = np.array([p[0] for p in remaining])
        ends = np.array([p[-1] for p in remaining])
        ds = np.linalg.norm(starts - pos, axis=1)
        de = np.linalg.norm(ends - pos, axis=1)
        i_s, i_e = int(ds.argmin()), int(de.argmin())

        if ds[i_s] <= de[i_e]:
            idx, flip, dist = i_s, False, ds[i_s]
        else:
            idx, flip, dist = i_e, True, de[i_e]

        nxt = remaining.pop(idx)
        if flip:
            nxt = nxt[::-1]

        if dist <= join_tol:
            current = np.vstack([current, nxt])
        else:
            out.append(current)
            current = nxt
        pos = current[-1]

    out.append(current)
    return out


def resample_polyline(points, spacing):
    """Return approximately evenly spaced points along a polyline."""
    if len(points) < 2:
        return points.copy()

    points = np.asarray(points, dtype=float)
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = cumulative[-1]

    if total == 0:
        return points[:1].copy()

    distances = np.arange(0, total, spacing)
    if len(distances) == 0 or distances[-1] < total:
        distances = np.append(distances, total)

    result = []
    for d in distances:
        i = np.searchsorted(cumulative, d, side="right") - 1
        i = min(i, len(points) - 2)
        seg = lengths[i]
        if seg == 0:
            result.append(points[i].copy())
        else:
            t = (d - cumulative[i]) / seg
            result.append(points[i] + t * (points[i + 1] - points[i]))
    return np.asarray(result)


def pixel_to_mm(points, image_shape, drawing_width_mm):
    """Map image pixels to mm. Origin is bottom-left of the drawing."""
    height, width = image_shape[:2]
    scale = drawing_width_mm / width
    xy = points.copy()
    xy[:, 0] *= scale
    xy[:, 1] = (height - xy[:, 1]) * scale
    return xy


def process(args):
    gray = load_gray(args.image, args.max_size)
    raw_paths = EXTRACTORS[args.mode](gray, args)

    simplified = [simplify_path(p, args.epsilon) for p in raw_paths]
    ordered = order_and_join(simplified, args.join_tol)
    # Length filter AFTER joining: skeleton tracing makes many tiny fragments
    # that only become meaningful strokes once re-linked.
    if args.mode != "contour":
        ordered = [p for p in ordered if path_length(p) >= args.min_length]

    processed = []
    for p in ordered:
        sampled = resample_polyline(p, args.spacing)
        if len(sampled) >= 2:
            processed.append(pixel_to_mm(sampled, gray.shape, args.width_mm))
    return gray, raw_paths, processed


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_csv(paths, filename):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "point", "x_mm", "y_mm", "pen_down"])
        for path_index, path in enumerate(paths):
            for point_index, (x, y) in enumerate(path):
                writer.writerow([path_index, point_index, f"{x:.3f}", f"{y:.3f}", True])


def save_rapid(paths, filename, z=0.0):
    """Simple RAPID-oriented coordinate listing (no robtargets: tool/wobj are robot-specific)."""
    with open(filename, "w") as f:
        f.write("! Generated by robot_drawing_poc.py\n")
        f.write("! Coordinates are X,Y,Z in mm.\n\n")
        for path_index, path in enumerate(paths):
            f.write(f"! PATH {path_index}\n")
            for x, y in path:
                f.write(f"!  [{x:.3f}, {y:.3f}, {z:.3f}]\n")
            f.write("\n")


def save_svg(paths, filename, width_mm):
    """Intermediate/inspectable vector file (y flipped back so it looks right in a viewer)."""
    all_pts = np.vstack(paths) if paths else np.zeros((1, 2))
    h_mm = float(all_pts[:, 1].max())
    with open(filename, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{h_mm:.1f}mm" '
                f'viewBox="0 0 {width_mm} {h_mm:.3f}">\n')
        f.write('<g fill="none" stroke="black" stroke-width="0.3" stroke-linecap="round" stroke-linejoin="round">\n')
        for p in paths:
            d = "M " + " L ".join(f"{x:.2f},{h_mm - y:.2f}" for x, y in p)
            f.write(f'<path d="{d}"/>\n')
        f.write("</g>\n</svg>\n")


def plot_result(gray, paths, width_mm, output_png=None, show=False, show_points=True):
    """Two linked panels in robot coordinates (mm, origin bottom-left).

    Left:  generated paths drawn over the source image -> "does it match the input?"
    Right: what the robot will actually do -> pen-down strokes coloured by drawing
           order (dark=first, bright=last), points, start/end markers, and pen-up
           travel moves as dashed red lines.

    The axes are shared, so zooming one panel zooms the other.
    """
    h_px, w_px = gray.shape[:2]
    height_mm = h_px * width_mm / w_px
    extent = (0, width_mm, 0, height_mm)  # left, right, bottom, top (image row 0 = top)
    n = len(paths)

    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.03], wspace=0.15)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1], sharex=ax_l, sharey=ax_l)  # zoom/pan linked
    cax = fig.add_subplot(gs[0, 2])

    # --- left: overlay on source -------------------------------------------
    ax_l.imshow(gray, cmap="gray", extent=extent, origin="upper", alpha=0.45)
    for path in paths:
        ax_l.plot(path[:, 0], path[:, 1], "-", linewidth=1.0, color="tab:red")
        if show_points:
            ax_l.plot(path[:, 0], path[:, 1], ".", markersize=2.5, color="black")
    ax_l.set_title("Overlay: generated points on source image")

    # --- right: robot motion -----------------------------------------------
    cmap = plt.get_cmap("viridis")
    ms = 5 if n <= 40 else (3 if n <= 150 else 1.8)  # smaller markers for dense drawings
    for i, path in enumerate(paths):
        color = cmap(i / max(n - 1, 1))
        ax_r.plot(path[:, 0], path[:, 1], "-", linewidth=1.0, color=color)
        if show_points:
            ax_r.plot(path[:, 0], path[:, 1], ".", markersize=2.5, color=color)
        ax_r.plot(*path[0], "o", markersize=ms, color="limegreen", markeredgecolor="black", zorder=3)
        ax_r.plot(*path[-1], "s", markersize=ms * 0.8, color="red", markeredgecolor="black", zorder=3)
        if n <= 40:
            ax_r.annotate(str(i), path[0], textcoords="offset points", xytext=(4, 4), fontsize=8)

    travel = 0.0
    for i in range(n - 1):
        a_, b_ = paths[i][-1], paths[i + 1][0]
        travel += float(np.linalg.norm(b_ - a_))
        ax_r.plot([a_[0], b_[0]], [a_[1], b_[1]], "--", linewidth=0.8, color="red", alpha=0.6)

    n_pts = sum(len(q) for q in paths)
    ax_r.set_title(f"Robot motion: {n} strokes, {n_pts} points, pen-up travel {travel:.0f} mm\n"
                   "green dot = stroke start, red square = stroke end, dashed red = pen up")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, max(n - 1, 1)))
    fig.colorbar(sm, cax=cax, label="stroke index (drawing order)")

    for ax in (ax_l, ax_r):
        ax.set_xlim(-0.03 * width_mm, 1.03 * width_mm)
        ax.set_ylim(-0.03 * height_mm, 1.03 * height_mm)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X [mm]")
        ax.set_ylabel("Y [mm]")
        ax.grid(True, alpha=0.3)
    ax_r.tick_params(labelleft=True)  # sharey hides these by default
    if output_png:
        fig.savefig(output_png, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Image to robot drawing points")
    p.add_argument("image")
    p.add_argument("--mode", choices=EXTRACTORS.keys(), default="contour")

    g = p.add_argument_group("common")
    g.add_argument("--spacing", type=float, default=3.0, help="Point spacing in px (default 3)")
    g.add_argument("--epsilon", type=float, default=1.0, help="Simplification tolerance in px")
    g.add_argument("--width-mm", type=float, default=200.0, help="Drawing width in mm")
    g.add_argument("--max-size", type=int, default=1200, help="Downscale longest side to this many px")
    g.add_argument("--join-tol", type=float, default=3.0, help="Merge strokes whose gap is below this (px)")
    g.add_argument("--min-length", type=float, default=15.0, help="Drop strokes shorter than this (px)")
    g.add_argument("--prefix", default="robot_drawing")
    g.add_argument("--show", action="store_true", help="Open an interactive (zoomable) preview window; PNG is always saved")
    g.add_argument("--no-points", action="store_true", help="Preview: hide point markers (faster for dense drawings)")

    g = p.add_argument_group("contour / centerline")
    g.add_argument("--min-area", type=float, default=10.0)
    g.add_argument("--invert", action="store_true")

    g = p.add_argument_group("portrait: lines")
    g.add_argument("--detail", type=float, default=1.5,
                   help="Line scale (sigma px). Lower = more fine detail, higher = bolder/simpler")
    g.add_argument("--edge-threshold", type=float, default=0.02,
                   help="Line sensitivity. Higher = fewer lines")
    g.add_argument("--contrast", type=float, default=2.0, help="CLAHE clip limit, 0 = off")
    g.add_argument("--min-blob", type=int, default=30, help="Remove ink blobs smaller than this (px area)")

    g = p.add_argument_group("portrait: tone")
    g.add_argument("--hatch", action="store_true", help="Add hatching in dark regions")
    g.add_argument("--cross-hatch", action="store_true", help="Second hatch direction in the darkest areas")
    g.add_argument("--hatch-spacing", type=float, default=5.0)
    g.add_argument("--hatch-threshold", type=int, default=90, help="Gray level (0-255) below which to hatch")
    g.add_argument("--cross-hatch-threshold", type=int, default=50)

    args = p.parse_args()

    gray, raw, paths = process(args)

    csv_file = Path(args.prefix + ".csv")
    rapid_file = Path(args.prefix + ".rapid.txt")
    svg_file = Path(args.prefix + ".svg")
    preview_file = Path(args.prefix + "_preview.png")

    save_csv(paths, csv_file)
    save_rapid(paths, rapid_file)
    save_svg(paths, svg_file, args.width_mm)
    plot_result(gray, paths, args.width_mm, preview_file, args.show, not args.no_points)

    total_pts = sum(len(q) for q in paths)
    travel = sum(np.linalg.norm(paths[i + 1][0] - paths[i][-1]) for i in range(len(paths) - 1))
    print(f"Extracted {len(raw)} raw strokes -> {len(paths)} after joining")
    print(f"Total robot points: {total_pts}")
    print(f"Pen-up travel: {travel:.0f} mm")
    print(f"CSV: {csv_file}\nRAPID: {rapid_file}\nSVG: {svg_file}\nPreview: {preview_file}")


if __name__ == "__main__":
    main()
