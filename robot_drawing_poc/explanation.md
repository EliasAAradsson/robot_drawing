# Explanation

The whole script is built around one data type: a list of `(N, 2)` NumPy arrays, where each array is one continuous pen-down stroke. Every extractor produces that, and every later stage consumes and returns it. That is why the extractors can be swapped freely.

The flow in `process()` is:

```
load_gray → EXTRACTORS[mode] → simplify → order_and_join → (filter short) → resample → pixel_to_mm → export
```

## 1. Loading and binarizing

`load_gray` reads the image as grayscale and downsizes it so the longest side is at most 1200 px (`INTER_AREA` is the right interpolation for shrinking). This keeps skeleton tracing fast and makes pixel-based parameters mean the same thing regardless of input size.

`binarize` runs Otsu thresholding, which picks the black/white cutoff automatically from the histogram. It then assumes the majority colour is the background. If the mean is above 127, the image is mostly white, so it inverts, leaving the ink as white on black. `--invert` skips that guess and forces dark pixels to be ink.

## 2. The three extractors

**Contour** uses `cv2.findContours` with `RETR_LIST` (all contours, including holes) and `CHAIN_APPROX_NONE` (every boundary pixel). It drops tiny shapes by area and appends the first point to the end to close each loop. The result is outlines of filled shapes.

**Centerline** is the more interesting one. It skeletonizes the binary mask, thinning every stroke to 1 px wide, using OpenCV's `ximgproc.thinning` if available and falling back to scikit-image. Then `trace_skeleton` turns that pixel skeleton into polylines:

- It puts all skeleton pixels in a set and counts each pixel's 8-connected neighbours (its degree).
- Pixels with degree ≠ 2 are "nodes": endpoints (degree 1) and junctions (degree 3 or more). Degree-2 pixels are just the middle of a line.
- From each node, for each neighbour, `walk` follows the line pixel by pixel until it hits another node. It tracks visited edges as undirected pairs so nothing is traced twice, and it prefers 4-connected steps to get straighter paths.
- A second loop catches closed loops, which have no nodes at all, so the first loop never reaches them.

This breaks strokes at every junction, and thinned skeletons often have small spurious junctions at corners. That is why the later join step exists.

**Portrait** is a pipeline in itself:

- *Edge detection by Difference of Gaussians.* It blurs the image at two scales (`detail` and `detail × 1.6`) and subtracts them. At a dark line, the narrow blur is darker than the wide blur, so the difference is negative. Thresholding at `-edge_threshold` gives stroke-like bands. CLAHE (local contrast equalization) is applied first so flat photos still yield edges, and `BORDER_REPLICATE` stops fake lines appearing at the image frame.
- *Cleanup.* `remove_small_blobs` uses connected-component stats to discard specks, then the same skeletonize and trace as centerline mode turns the bands into single-pixel lines.
- *Hatching.* `hatch_dark_regions` blurs the image and thresholds for dark areas. Instead of doing geometry at an angle, it rotates the mask so the hatch direction becomes image rows. It samples every `spacing`-th row, finds the horizontal runs of "dark" pixels by differencing the row with padding (+1 is a run start, -1 is a run end), and makes each run a two-point line segment. Those endpoints are rotated back with the inverse affine matrix. The canvas is enlarged to the image diagonal so rotation doesn't clip corners. Cross-hatching is the same call at -45° with a darker threshold.

## 3. Shared post-processing

**Simplify** uses `approxPolyDP` (Douglas-Peucker), which drops points that lie within `epsilon` px of a straight line between their neighbours. Skeleton paths have a point at every pixel, so this removes the staircase noise. Closed paths are detected by first point == last point and simplified as closed.

**Order and join** is a greedy nearest-neighbour pass to reduce pen-up travel. Starting from the first stroke, it finds the remaining stroke whose start or end is closest to the current pen position. If the closest point is an end, the stroke is reversed. If the gap is within `join_tol`, the stroke is concatenated onto the current one instead of lifting the pen. This is what stitches the skeleton fragments back together. Greedy nearest-neighbour is not optimal (the classic TSP weakness), but it is cheap and decent.

After that, non-contour modes drop strokes shorter than `min_length` px. This runs after joining so fragments that merge into long strokes survive.

**Resample** makes the points evenly spaced, which is good for constant robot speed:

- It computes the cumulative arc length along the polyline.
- It generates target distances `0, spacing, 2·spacing, …, total`.
- For each distance, `searchsorted` finds which segment it falls in, and linear interpolation gives the point.

Note that this happens in pixel space, which is why `--spacing` is in px.

**Pixel to mm** scales by `width_mm / width_px` and flips Y (`height - y`), because images have the origin at the top-left with Y down, while the robot frame has the origin at the bottom-left with Y up.

## 4. Output

The CSV, JSON and RAPID writers just dump coordinates. The RAPID file is only commented coordinate lists, since real `MoveL` commands need robot-specific tool and work-object data. The SVG writer flips Y back so it looks right in a viewer. The preview plot has two panels with shared axes: an overlay on the source image, and the robot's view, with strokes coloured by drawing order and the pen-up travel moves drawn as dashed red lines.

One thing to watch: `save_csv` writes `pen_down=True` for every point, so pen-up moves are implicit. Whatever consumes the files has to infer them from path boundaries, which is the gap between the last point of one path and the first of the next.

## What actually is the paths type. Looks weird?

Clarifying what the Paths type actually represents.

It looks weird because it isn’t really a type in the code. Paths appears only in the docstring comment at the top. There is no Paths = ... line anywhere, so Python never sees it. It’s a convention the author uses to describe what every extractor returns and every later stage expects.

Concretely, it’s a plain Python list of NumPy arrays, where each array has shape (N, 2):
python

```python
paths = [
    np.array([[10.0, 20.0],
              [11.0, 22.0],
              [13.0, 25.0]]),      # stroke 0: 3 points

    np.array([[100.0, 40.0],
              [105.0, 40.0]]),     # stroke 1: 2 points (a straight segment)
]
```

Each array is one stroke. The robot puts the pen down at the first row, follows the rows in order, and lifts at the last row.
Each row is [x, y]. The first column is x and the second is y, in pixel coordinates with x to the right and y down (image convention). They only become millimetres, with y up, in pixel_to_mm at the very end.
Pen-up moves aren’t stored. They are implied by the gap between the end of paths[i] and the start of paths[i+1]. That’s why plot_result draws the dashed red lines between those two points, and why order_and_join cares so much about which stroke comes next.
Arrays can have different lengths. That’s why it’s a list of arrays rather than one big 3D array.
Closed shapes (contour mode) are just strokes whose last row repeats the first row. Nothing marks them as special except that simplify_path checks for that.

You can see the shape being produced in the extractors. extract_contour builds pts with c[:, 0, :].astype(float), which reshapes OpenCV’s awkward (N, 1, 2) contour format into (N, 2). trace_skeleton ends with np.array([(x, y) for y, x in p]), which swaps the (row, col) order of the pixel set into (x, y). hatch_dark_regions makes (2, 2) arrays, one segment each.

If you want it to be a real, checkable type, you could add this near the top:

```python

from typing import List
import numpy.typing as npt

Paths = List[npt.NDArray[np.float64]]  # each array shape (N, 2)
```

Python won’t enforce the (N, 2) shape at runtime, but it would make the function signatures self-documenting (def simplify_path(...) -> ..., def extract_contour(gray, args) -> Paths) and let editors and type checkers help.

## What does this do then?: from pathlib import Path

That’s unrelated to the Paths convention, and the similar names are a coincidence. pathlib.Path is a standard-library class for working with file system paths (like "output/drawing.csv"), whereas Paths in the docstring means drawing strokes.

In this script it’s used in exactly one place, main():
python

```python
csv_file = Path(args.prefix + ".csv")
rapid_file = Path(args.prefix + ".rapid.txt")
svg_file = Path(args.prefix + ".svg")
preview_file = Path(args.prefix + "_preview.png")
json_file = Path(args.prefix + ".json")
```

Each line takes a string like "robot_drawing.csv" and wraps it in a Path object, which is then passed to the save functions and printed at the end.

Honestly, it isn’t doing much here. The save functions would work identically with plain strings, since open() accepts both. A Path object gives you conveniences like .exists(), .parent, .suffix, .with_suffix(".svg"), and the / operator for joining (Path("out") / "drawing.csv"), but the script doesn’t use any of them. Those five lines are the only use.

It would earn its place if you tidied this up, for example:

```python
out = Path(args.prefix)
csv_file = out.with_suffix(".csv")
```

Or if you added an --output-dir option and used Path(output_dir) / "drawing.csv", plus mkdir(exist_ok=True) to create the folder. As written, it’s a habit more than a necessity.

## What is scikit-image used for?

Explaining fallback logic for an image-skeletonization library choice.
Explaining fallback logic for an image-skeletonization library choice.

In this script it has exactly one job: a fallback for skeletonizing, the step that thins thick strokes down to 1 px centerlines.

```python
def skeletonize(mask):
    try:
        return cv2.ximgproc.thinning(mask) > 0  # needs opencv-contrib
    except AttributeError:
        from skimage.morphology import skeletonize as sk
        return sk(mask > 0)
```

The preferred route is OpenCV’s cv2.ximgproc.thinning. That function lives in the “extra modules” package, opencv-contrib-python, and isn’t in the standard opencv-python package. If you only have the standard one, cv2.ximgproc doesn’t exist, and accessing it raises AttributeError. The except catches that and uses scikit-image’s skeletonize instead, which does the same job (bool mask in, 1 px wide bool skeleton out).

The import sits inside the except block, so scikit-image is only loaded if it’s actually needed. That’s also why it’s listed in the docstring’s pip install line: so the fallback always works.

Some practical consequences:

It only matters for centerline and portrait modes. contour mode never calls skeletonize.
If you install opencv-contrib-python instead of opencv-python, scikit-image becomes unnecessary. Don’t install both OpenCV packages together, as they conflict.
The two skeletonizers use different algorithms, so they can produce slightly different skeletons from the same mask. The results from the two setups aren’t guaranteed to be identical.

scikit-image is a general image-processing library (filters, morphology, segmentation, feature detection), but this script uses none of that beyond this one function.
