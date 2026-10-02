# Robot Drawing Proof of Concept

## Install

```bash
pip install opencv-python numpy matplotlib
```

## Run

```bash
python3 robot_drawing_poc.py shape.png
```

Useful controls:

```bash
python3 robot_drawing_poc.py shape.png --spacing 2 --epsilon 0.5 --width-mm 200
```

- `--spacing`: approximately how far apart generated points are.
- `--epsilon`: contour simplification tolerance. Larger values mean fewer/simpler points.
- `--width-mm`: physical width of the final drawing.
- `--min-area`: ignore tiny contours.

The program produces:

- `robot_drawing.csv` — path/point/X/Y data
- `robot_drawing.rapid.txt` — RAPID-oriented coordinate comments
- `robot_drawing_preview.png` — visual preview

## Important

The generated coordinates are 2D drawing coordinates only. They are not yet complete ABB `robtarget` definitions. The ABB tool, workobject, orientation, Z height, and pen-up/pen-down mechanism are robot-specific and should be added in the next stage.
