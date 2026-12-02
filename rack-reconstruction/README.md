# Strawberry Rack Reconstruction

This source accompanies the [TOVEP strawberry rack research film](https://luoyanai.github.io/projects/tovep/#video). It uses multiview RGB video to reconstruct a rack, localize visible fruit connections, and project candidate picking poses into real and rendered views. The [four-crop RGB-D benchmark](../README.md) is documented at the repository root.

## Run the RGB pipeline

From this directory, install the dependencies with Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python -m agrirsi reconstruct walkway.mp4 --at 3 --output results
```

Use a recording with a clear rack view and camera translation. Set `--at` to a time in that view, in seconds. The run writes a JSON report, a colored PLY cloud, camera parameters, and an OpenUSD scene when the scene passes its geometry checks.

## Reproduce the rack demonstration

Use the original recording as `agriculture.mp4` for these steps. The [reviewed observations](agrirsi/data/rack90_stems.json) refer to specific frames in that recording. Assign your own observations when adapting the stem localization workflow to another scene.

```sh
python -m agrirsi reconstruct agriculture.mp4 --at 3 --output results
python -m agrirsi rack-stems agriculture.mp4
python -m agrirsi.stem_segments
```

`rack-stem-segments.json` records the proposed stem interval, midpoint, tool transform, camera views, and reprojection checks for each reviewed target. The reference frame uses camera 90 with X right, Y down, and Z forward. One length unit is the distance between cameras 90 and 103. Metric tool positioning requires calibrated scale and hand–eye extrinsics. The pose is a geometric candidate, with stem identity and tool clearance to be verified at the plant. Diagnostic images use a CJK font such as Microsoft YaHei, Noto Sans CJK, or PingFang.

### Gaussian reconstruction

Install the optional Python rendering dependencies and get the [Brush 0.3.0 CLI](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) for your platform. Substitute the path to that executable for `PATH_TO_BRUSH` below.

```sh
python -m pip install -r requirements-gaussian.txt
python -m agrirsi.gaussian_dataset --start 16 --stop 125
python -m agrirsi.gaussian_seed --dataset results/rack_gaussian/dataset.json
python -m agrirsi.gaussian_train results/rack_gaussian --brush PATH_TO_BRUSH --output results/gaussian-base
python -m agrirsi.gaussian_train results/rack_gaussian --brush PATH_TO_BRUSH --initial-model results/gaussian-base/scene-splats.ply --steps 3000 --resolution 1920 --checkpoint 750
python -m agrirsi.gaussian_fusion
python -m agrirsi.gaussian_quality
```

The dataset manifest records the registered training and held-out views. `scene-fusion.json` associates the measured stem intervals with compatible Gaussian centers. `quality.json` reports the held-out image comparisons.
