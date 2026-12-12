# Free-Throw Analysis

Capstone project of Team 2627-sem1-it332-13, Cebu Institute of Technology – University.

We evaluate how closely single-camera pose-estimation models match manually
annotated 2D references for basketball free throws. The system measures
accuracy. It does not claim to improve shooting.

**New to the project? Read [docs/START_HERE.md](docs/START_HERE.md).**

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```
uv sync
uv run pytest
```

## Analyse one clip

```
uv run freethrow analyze path/to/clip.mp4 --hand right
uv run freethrow analyze path/to/clip.mp4 --hand right --fps 30
```

The first run downloads the MediaPipe model. Each run saves to `outputs/`:

| File | Contents |
|---|---|
| `overlay.mp4` | The clip with the detected joints and angles drawn on it |
| `keypoints.csv` | Every detected joint with its raw confidence |
| `measurements.csv` | Angles per frame; `NA` when a joint is missing or uncertain |

Videos, results and model files are ignored by Git. **Never commit participant videos.**

## Status

Working: clip reading, 60 to 30 FPS downsampling, MediaPipe Pose, five angles,
and the error metric functions. Not built yet: annotation, the other four
models, the web app and database, and reports.
