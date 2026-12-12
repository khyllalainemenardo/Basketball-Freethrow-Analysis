# Basketball Free-Throw Analysis

**Accuracy Evaluation of Single-Camera Human Pose Estimation for Basketball Free-Throw Analysis**

A capstone project of Team 2627-sem1-it332-13, College of Computer Studies,
Cebu Institute of Technology – University.

## About the project

Pose-estimation models can find a player's joints in an ordinary phone video. But
how accurate are the joint angles they give during a free throw?

We plan to answer this by running several released models on the same free-throw
clips and comparing their results with joints labelled by hand. We will compare
them by model, camera view, frame rate, joint and shooting phase.

This project measures accuracy. It does not promise to improve anyone's shooting,
and its 2D angles are not true 3D joint angles.

## Team

- Albert Matthew V. Villegas
- Khylla Laine C. Menardo
- Junjey V. Pagadora
- Jethro Salindato
- Jehryn D. Laurino

## Progress

| Feature | Status |
|---|---|
| Read clips and downsample 60 FPS to 30 FPS | Working |
| MediaPipe Pose | Working |
| Joint angles, CSV output and overlay video | Working |
| Error metric functions (MAE, RMSE, bias, NME, coverage) | Written and tested; not yet used on real labels |
| Comparison with hand-labelled references | Next |
| MoveNet, YOLO-Pose, RTMPose, RF-DETR Keypoint | Planned, if feasible |
| Participant, consent and trial management | Planned |
| Annotation page with two-annotator agreement | Planned |
| Web dashboard and reports | Planned |

There are no accuracy results yet.

## What it measures

| Measurement | Meaning |
|---|---|
| `knee_flexion` | Knee bend; 0° is a straight leg |
| `hip_flexion` | Hip bend; 0° is upright |
| `elbow_angle` | 180° is a straight arm |
| `shoulder_angle` | Angle between torso and upper arm; 0° is the arm hanging down |
| `forearm_from_vertical` | 0° is the forearm pointing straight up |

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```
git clone https://github.com/khyllalainemenardo/Basketball-Freethrow-Analysis.git
cd Basketball-Freethrow-Analysis
uv sync
uv run pytest
```

## Analyse a clip

```
uv run freethrow analyze path/to/clip.mp4 --hand right
```

Use `--hand left` for a left-handed shooter, and `--fps 30` to downsample a
60 FPS clip. The first run downloads the MediaPipe model.

Each run saves three files in its own folder inside `outputs/`:

| File | Contents |
|---|---|
| `overlay.mp4` | The clip with the detected joints and angles drawn on it |
| `keypoints.csv` | Every detected joint with its raw confidence |
| `measurements.csv` | Angles per frame; `NA` when a joint is missing or uncertain |

The "Measured" percentage printed at the end is how often the model gave a value.
It is not accuracy.

## For team members

Start with [docs/START_HERE.md](docs/START_HERE.md) for the code guide, build order
and open questions for our adviser.

**Never commit participant videos or data.** Git ignores `.mp4` and `.mov` files and
the `data/` and `outputs/` folders, but check before every commit.

## Built with

Python, [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker),
[OpenCV](https://opencv.org/) and [NumPy](https://numpy.org/)
