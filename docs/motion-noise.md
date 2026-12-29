# Motion noise

The motion settings (`ConstantVelocity`) say how much real objects drift and change
speed, and how wrong detections are. This page says where the defaults come from,
and which values to use for a camera that never moves.

## A camera that never moves

These values predict better if the camera is fixed:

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

Do not use them if the camera pans, shakes or is carried: tracks then lose their
objects more often.

## How the defaults were chosen

The data is [MEVA](https://mevadata.org), videos from fixed security cameras with
hand-made boxes of people and vehicles, under a licence that allows commercial use
(CC BY 4.0).

1. Take windows of 4 seconds in which an object moves, half of them with fast ones.
2. Copy each window as seen by a moving camera: random pans of about 5 degrees per
   second and tilts of about 2.
3. Add detection errors of 5% of the box size, and hide the object for half a second.
4. Track it at 30, 15, 10 and 5 frames per second with each of 240 settings. The
   score is the overlap (IoU) of the predicted and the true box, half while the object
   is visible and half when it reappears.
5. Among settings within 0.005 of the best score, prefer more `velocity_noise`: losing
   a fast object costs more than a slightly rougher box.

The settings were chosen on four of the seven recording days. Scores, averaged over
four random draws:

| Position, velocity, start velocity noise | Chosen on | Other days |
|---|---:|---:|
| 0.35, 0.75, 1.0: the default | 0.5707 | 0.5555 |
| 0.2, 0.5, 1.0: the best | 0.5732 | 0.5577 |
| 0.5, 1.0, 1.0: what the rule picks | 0.5684 | 0.5533 |

The default is what the rule picked in our first run, which used a single draw.
Averaged over more draws it picks the last row. All three are nearly equal, and the
default is closer to the best, so we kept it.

For fixed cameras alone, the rule picks the values above. They score 0.7935 on the
other days, and the defaults 0.7454.

`detection_noise` (0.05) is an assumption, not a measurement: MEVA has no detector. It
means that the centre and size of a detected box are typically off by 5% of its size. With 0.03 and 0.08
the choice for fixed cameras was the same. `start_position_noise` equals it, because a
track starts from a detection.

## Limits

- The camera motion is simulated.
- MEVA shows people and vehicles. Sports, animals or drone videos may need more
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
