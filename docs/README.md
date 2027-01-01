# tracky documentation

Start with the [quickstart](quickstart.md) for detector input, track output, and frame timing.

## Guides

| I want to | Read |
|---|---|
| Track a video without writing code | [Command line](command-line.md) |
| Connect my detector and read the tracks | [Quickstart](quickstart.md) |
| Pick a tracker, or fix lost and swapped IDs | [Choose and tune a tracker](choose-a-tracker.md) |
| Track from a camera that pans, zooms, or shakes | [Moving cameras](moving-cameras.md) |
| Match objects by appearance (ReID) | [Match by appearance](reid.md) |
| Track ships, vehicles, or parcels with rotated boxes | [Rotated boxes](rotated-boxes.md) |
| Track live video or many cameras, or save a running tracker | [Use tracky in an application](deployment.md) |
| Save tracks to a file, score them, or find out why an ID changed | [Tools](tools.md) |

## Reference

- [Presets](presets.md): the options and papers of all 11 trackers
- [Configuration](config.md): every setting, and how to build your own tracker

## Accuracy and speed

- [Detailed benchmark results](benchmark.md): 11 tracky presets and 14 trackers from other packages on the same boxes
- [Benchmark guide](../benchmarks/README.md): repeat the benchmark, or run it on your own data
- [Accuracy](accuracy.md): MOT17 with its public boxes, with and without camera motion
- [Motion noise](motion-noise.md): where the motion defaults come from

## For contributors

- [Contributing](../CONTRIBUTING.md): build steps, checks, and rules
- [Status](STATUS.md): what is done, and what is next
- [Plan](PLAN.md): historical roadmap (see [Status](STATUS.md) for current work)
- [Decisions](decisions): the reasons behind each design
- [Provenance](../PROVENANCE.md): the paper behind each algorithm
