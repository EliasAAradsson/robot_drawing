# Robot Drawing Proof of Concept

Converts an image into ordered XY stroke paths (in mm) that a drawing robot can follow. It handles both simple shapes and photographic portraits.

```
Image -> [extractor] -> Paths -> simplify -> order & join -> resample -> mm -> CSV / RAPID / SVG / preview
```

## Install

Preferably in a Python virtual environment:

```bash
pip install opencv-python numpy matplotlib scikit-image
```

`scikit-image` is used for skeletonizing (thinning) in the `centerline` and `portrait` modes. If you have `opencv-contrib-python` installed instead, OpenCV's own thinning is used and `scikit-image` is not needed.

## Run

```bash
# Filled shapes / logos (outlines)
python3 robot_drawing_poc.py shape.png --mode contour

# Thin-stroke line art (one line down the middle of each stroke)
python3 robot_drawing_poc.py sketch.png --mode centerline

# Photographs / portraits
python3 robot_drawing_poc.py face.jpg --mode portrait

# Portrait with shading and an interactive preview window
python3 robot_drawing_poc.py face.jpg --mode portrait --hatch --cross-hatch --show
```

If `--mode` is omitted, `contour` is used.

## Modes

| Mode | Use for | How it works |
|------|---------|--------------|
| `contour` | Solid black/white shapes | Otsu threshold, then the outline of each shape (OpenCV `findContours`). Loops are closed explicitly. |
| `centerline` | Thin line drawings | Otsu threshold, thin to a 1 px skeleton, trace the skeleton into strokes. Avoids the double outline that `contour` gives for thin lines. |
| `portrait` | Photos | Optional contrast boost (CLAHE), Difference-of-Gaussians edge mask, small-blob removal, skeleton tracing. Optional hatching for dark areas. |

## Options

### Common (all modes)

- `--spacing` (default 3): distance between generated points, in image pixels.
- `--epsilon` (default 1): path simplification tolerance in pixels. Larger gives fewer, simpler points.
- `--width-mm` (default 200): physical width of the final drawing. Height follows the image aspect ratio.
- `--max-size` (default 1200): the longest image side is downscaled to this many pixels before processing. Pixel-based parameters (`--spacing`, `--epsilon`, `--detail`, `--min-length`) refer to this working size. Use a very large value to disable downscaling.
- `--join-tol` (default 3): strokes whose ends are closer than this (pixels) are merged into one pen-down stroke. Use `0` to keep strokes strictly separate.
- `--min-length` (default 15): drop strokes shorter than this (pixels). Applies to `centerline` and `portrait`, after joining.
- `--prefix` (default `robot_drawing`): prefix for all output files.
- `--show`: also open an interactive, zoomable preview window. The PNG is always saved.
- `--no-points`: hide point markers in the preview (cleaner and faster for dense drawings).

### `contour` and `centerline`

- `--invert`: treat light pixels as the drawing instead of dark.
- `--min-area` (default 10): `contour` mode only. Ignore outlines smaller than this pixel area.

### `portrait`: lines

- `--detail` (default 1.5): line scale in pixels. Lower gives finer detail (hair, skin texture). Higher gives only bold features.
- `--edge-threshold` (default 0.02): line sensitivity. Higher gives fewer lines.
- `--contrast` (default 2.0): CLAHE strength for flat or low-contrast photos. `0` turns it off.
- `--min-blob` (default 30): remove ink blobs smaller than this many pixels (noise).

### `portrait`: tone (optional hatching)

- `--hatch`: add 45-degree hatch lines in dark regions.
- `--cross-hatch`: add a second, perpendicular direction in the darkest regions.
- `--hatch-spacing` (default 5): distance between hatch lines in pixels.
- `--hatch-threshold` (default 90): gray level (0-255) below which areas are hatched. Raise it to shade more of the image.
- `--cross-hatch-threshold` (default 50): gray level below which the second direction is added.

### Tuning tips for portraits

- Too noisy: raise `--edge-threshold` (e.g. 0.03) and/or `--detail` (e.g. 2.0), or raise `--min-blob` and `--min-length`.
- Missing features: lower `--edge-threshold` (e.g. 0.01) and/or `--detail` (e.g. 1.0).
- Busy backgrounds are drawn too. Crop or mask the image before running it.
- Check the result in the preview and adjust. Each run takes seconds.

## Output files

- `robot_drawing.csv`: `path, point, x_mm, y_mm, pen_down`. Each `path` is one continuous stroke. The pen lifts between paths.
- `robot_drawing.rapid.txt`: RAPID-oriented coordinate comments (`[X, Y, Z]` in mm, Z fixed at 0).
- `robot_drawing.svg`: the final strokes as an SVG, viewable in any browser or editor.
- `robot_drawing_preview.png`: visual preview (see below).

Coordinates are in mm with the origin at the **bottom-left** of the drawing and Y pointing **up**. Strokes are ordered by nearest neighbour to reduce pen-up travel.

The console prints the number of raw strokes, the number after joining, the total point count, and the total pen-up travel.

## Preview

Every run saves a preview with two linked panels in robot coordinates (mm):

- **Left, overlay:** the generated points drawn over the source image. Use it to check that the paths match the input.
- **Right, robot motion:** strokes colored by drawing order, point markers, a green dot at each stroke start, a red square at each stroke end, and dashed red lines for pen-up moves. The title shows stroke count, point count and pen-up travel.

Zoom and pan are linked between the two panels when using `--show`.

## How it is structured

The stages share one data type, `Paths`: a list of `(N, 2)` pixel-coordinate arrays, one per continuous stroke. Only the extraction stage differs between modes. To add a new extraction method:

1. Write `extract_xxx(gray, args) -> Paths`.
2. Register it in the `EXTRACTORS` dictionary.
3. Add any new command-line options in `main()`.

Everything after extraction (simplification, ordering, resampling, mm conversion, export, preview) is reused.

## Changes from the previous version

- New `--mode` option (`contour`, `centerline`, `portrait`). `contour` keeps the original extraction method (the default).
- Closed outlines now end exactly on their start point, so the loop is complete.
- Strokes are reordered to reduce pen-up travel, and strokes with touching ends are merged. Before, they were sorted by length.
- Large images are downscaled to `--max-size` before processing.
- New outputs: the `.svg` file. The preview now overlays the generated points on the input and shows drawing order and pen-up moves. It was a plain path plot before.
- New options: `--mode`, `--max-size`, `--join-tol`, `--min-length`, `--invert`, `--show`, `--no-points`, and the portrait and hatching options.

## Important

The generated coordinates are 2D drawing coordinates only. They are not yet complete ABB `robtarget` definitions. The ABB tool, workobject, orientation, Z height, and pen-up/pen-down mechanism are robot-specific and should be added in the next stage.

## Known limitations

- Portrait mode extracts edges and tone only. It does not understand faces. Backgrounds and clothing are drawn along with the subject unless the image is cropped or masked first.
- Skeleton tracing can split a long line into several strokes at junctions. Joining repairs most of these, but not all.
- Skeleton tracing is pure Python, so very large images are slow. This is why `--max-size` exists.
