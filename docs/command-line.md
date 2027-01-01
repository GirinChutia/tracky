# Command line

`tracky run` tracks a video with an [Ultralytics](https://docs.ultralytics.com) model. It can save a
video with boxes, labels and trails, and write the tracks to a file.

## Install

```sh
pip install "tracky[video] @ git+https://github.com/GirinChutia/tracky"
pip install ultralytics
```

Ultralytics has its own license (AGPL-3.0). On Linux, drawing also needs the system packages
`libegl1`, `libgl1` and `libfontconfig1`.

## Examples

```sh
# Draw the tracks
tracky run video.mp4 --model yolo26n.pt --save out.mp4

# Use another tracker, or your own config file
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker bytetrack
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker config.toml

# Find small or distant objects
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --imgsz 1280

# Track only classes 0 and 2, without trails
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --classes 0 2 --no-trails

# Write the tracks to files, without a video
tracky run video.mp4 --model yolo26n.pt --export tracks.csv --export tracks.json
```

## Options

Pass `--save`, `--export` or both.

| Option | Default | What it does |
|---|---|---|
| `--model MODEL` | required | Ultralytics model name or path to its weights |
| `--save OUT.mp4` | none | Saves a video with the tracks drawn on it |
| `--export FILE` | none | Writes the tracks as `.csv`, `.txt` (MOT) or `.json` (COCO). Repeat it for several files |
| `--tracker NAME` | `tracky` | A [preset](presets.md), or a `.toml` or `.json` [config file](config.md#save-and-load) |
| `--imgsz N` | the model's own | Size at which the model sees each frame, 32 or more. Larger finds smaller objects, but runs slower |
| `--conf SCORE` | 0.1 | Lowest detection score to keep. tracky uses weak detections, so keep this low |
| `--classes ID ...` | all | Class IDs to keep |
| `--device DEVICE` | chosen by Ultralytics | For example `cpu` or `cuda:0` |
| `--no-trails`, `--no-labels` | | Leaves out trails or labels |
| `--force` | | Replaces output files that exist |

`tracky --version` prints the version.

## What it writes

- The video is an H.264 MP4 that browsers can play, with the input's size and frame times. Phone videos
  come out upright. There is no sound, and an odd width or height grows by one pixel.
- Track files have one row or entry for each track in each frame, with the detector's class names.
  [Export](tools.md#export-tracks-trackyexport) describes the three formats. A `.txt` file can't hold
  rotated boxes.

tracky writes each file under a temporary name and renames it when the whole run succeeds, so a
failed or stopped run leaves no broken files. It doesn't replace existing files without `--force`.

The command line doesn't support appearance yet, so it refuses trackers that need it, such as
`deepocsort`. Errors print one line and end with exit code 1 or 2.

## Draw on your own frames

`tracky.draw.Drawer` draws the same boxes, labels and trails in your own program. It needs the
`tracky[video]` install, but not Ultralytics:

```python
import numpy as np
from tracky import Tracker
from tracky.draw import Drawer

tracker = Tracker("tracky", fps=30)
drawer = Drawer(names={0: "person"})
image = np.zeros((120, 200, 3), dtype=np.uint8)
dets = np.array([[80, 30, 120, 110, 0.9, 0]], dtype=np.float32)
tracker.update(dets)
tracks = tracker.update(dets + np.array([4, 0, 4, 0, 0, 0], dtype=np.float32))
drawn = drawer.draw(image, tracks, time=1 / 30)
print(drawn.shape, drawn.dtype)
```

```text
(120, 200, 3) uint8
```

`draw` takes a `[height, width, 3]` uint8 image, the tracks and the time in seconds, which must not
go backward. It returns a new image and leaves yours unchanged. For a new video, call
`drawer.reset()` to forget the trails.

| `Drawer` option | Default | What it does |
|---|---|---|
| `names` | none | Class names, as a mapping or a list. A label is `person 12`, or `12` without a name |
| `trail_s` | 2.4 | Length of a trail, in seconds |
| `boxes`, `labels` | `True` | Draws the boxes and the labels |
| `brightness` | 0.86 | Darkens the image a little, so the tracks stand out |
| `color_order` | `"bgr"` | The order of your image's colors: `"bgr"` as in OpenCV, or `"rgb"` |
