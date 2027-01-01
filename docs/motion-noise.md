# Motion noise

The motion settings (`ConstantVelocity`) describe how much real objects drift and change
speed, along with the expected error in detector boxes. This page explains where the defaults
come from and which values fit a fixed camera.

## A camera that never moves

With a fixed camera, these values predict boxes more accurately:

```python
import dataclasses

import tracky

config = dataclasses.replace(
    tracky.presets.bytetrack(),
    motion=tracky.ConstantVelocity(
        position_noise=0.05, velocity_noise=0.2, start_velocity_noise=0.5
    ),
)
tracker = tracky.Tracker(config, fps=30)
```

Do not use them if the camera pans, shakes, or is carried: tracks then lose their
objects more often.

## How the defaults were chosen

The data is [MEVA](https://mevadata.org), videos from fixed security cameras with
human-annotated boxes of people and vehicles, under a license that allows commercial use
(CC BY 4.0).

1. Take windows of 4 seconds in which an object moves, half of them with fast objects.
2. Copy each window as seen by a moving camera: random pans of about 5 degrees per
   second and tilts of about 2.
3. Add detection errors of 5% of the box size, and hide the object for half a second.
4. Track it at 30, 15, 10, and 5 frames per second with each of 240 settings. The
   score is the overlap (IoU) of the predicted and the true box, half while the object
   is visible and half when it reappears.
5. Among settings within 0.005 of the best score, prefer more `velocity_noise`: losing
   a fast object costs more than a slightly rougher box.

The settings were chosen on four of the seven recording days. Scores, averaged over
four random draws:

| Position, velocity, start velocity noise | Chosen on | Other days |
|---|---:|---:|
| 0.35, 0.75, 1.0: the default | 0.5708 | 0.5556 |
| 0.2, 0.5, 1.0: the best | 0.5734 | 0.5579 |
| 0.5, 1.0, 1.0: what the rule picks | 0.5684 | 0.5533 |

The rule now picks the last row for fixed and moving cameras together. The default is what it picked in
our first run, which used a single draw. All three are nearly equal, and the default is
closer to the best, so we kept it.

For fixed cameras alone, the rule picks 0.05, 0.2 and 0.5, the values in the first
section. They score 0.7940 on the other days, and the defaults 0.7455. The best setting
for fixed cameras on the other days, 0, 0.1 and 0.5, scores 0.8035. We kept the rule's
pick, as in the first section.

`detection_noise` (0.05) is an assumption, not a measurement: MEVA has no detector. It
means that the center and size of a detected box are typically off by 5% of the box
size. The detection noise of a track is scaled by its predicted size, as in the engine.
With a `detection_noise` of 0.03 or 0.08, the choice for fixed cameras was the same. For fixed and moving cameras
together the rule picks 0.5, 1.5 and 2 with 0.03, and 0.35, 0.75 and 1 with 0.08. `start_position_noise`
equals `detection_noise`, because a track starts from a detection.

## Scope and limits

- The camera motion is simulated.
- MEVA shows people and vehicles. Sports, animals, or drone videos may need more
  `velocity_noise`.

## Reproduce

Download the folder `annotation/DIVA-phase-2/MEVA/kitware` of the
[MEVA data repository](https://gitlab.kitware.com/meva/meva-data-repo) (commit
`421841a`), and run:

```sh
python -m benchmarks.motion_noise FOLDER
```

"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the
Intelligence Advanced Research Projects Activity (IARPA), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used its boxes to choose
these numbers. None of its data is in this repository.
