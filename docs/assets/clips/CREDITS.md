# Clip credits

These clips show tracky on freely licensed videos. They are examples, and are not part of the
benchmark. We cut, resized and darkened the videos, and drew tracky's boxes, IDs and trails on them.
tracky ran with its default settings, and nobody corrected the boxes or IDs. The trails are smoothed.

| Clip | Video | Author | License of the clip |
|---|---|---|---|
| `street.webp` | [Diagonal crosswalk, Yonge and Dundas, Toronto](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm) | Raysonho @ Open Grid Scheduler / Grid Engine | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `dance.webp` | [Sattriya group dance](https://commons.wikimedia.org/wiki/File:Sattriya_Group_Dance.webm) | Kamal Das | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `boats.webp` | [Aerial view of sea and boats](https://commons.wikimedia.org/wiki/File:Aerial_view_of_sea_and_boats.webm) | Wayne McKelvie | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `sheep.webp` | [Fårflock (flock of sheep)](https://commons.wikimedia.org/wiki/File:F%C3%A5rflock.webm) | Jan Ainali | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `football.webp` | [France v Germany, 16 October 2018](https://commons.wikimedia.org/wiki/File:Match_de_football_France-Allemagne_-_16_octobre_2018_-_Phase_de_jeu_(1).ogv) | Like tears in rain | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `shop.webp` | [store-aisle-detection](https://github.com/intel-iot-devkit/sample-videos) | Intel | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `workers.webp` | [worker-zone-detection](https://github.com/intel-iot-devkit/sample-videos) | Intel | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `harbor.webp` | [Top View of a Boat Crossing the River](https://www.pexels.com/video/top-view-of-a-boat-crossing-the-river-4884643/) | Tom Fisk | [Pexels License](https://www.pexels.com/license/) |

The MIT and Apache licenses of tracky do not apply to these clips. The detectors are the
YOLOX-X models in the [benchmark guide](../../../benchmarks/README.md#what-it-downloads), and the
original [YOLOX-X](https://github.com/Megvii-BaseDetection/YOLOX) for sheep and boats. The
`harbor.webp` clip uses Ultralytics `yolo26s-obb.pt` at 1280 with only the `ship` class, and the
`tracky` preset with `geometry="oriented"`.
