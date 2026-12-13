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
| Label template and comparison with one label file (MAE, RMSE, bias, coverage) | Working; not yet used on real labels |
| Differences between two annotators' labels | Working; not yet used on real labels |
| Reviewer decisions, locked references and ICC | Next |
| MoveNet Lightning v4 | Optional, real inference and paired comparison verified |
| YOLO-Pose, RTMPose, RF-DETR Keypoint | Candidate models |
| Participant, consent and trial management | Planned |
| Annotation web page | Plain-frame annotation, versioned import and agreement |
| Website: add a clip, watch the joints, see the angles | Working, on one computer, no login |
| Accuracy reports | Per-run and common-pair statistics, CSV/JSON and browser print |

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

## Open the website

```
uv run freethrow web
```

Then open http://127.0.0.1:8000. Add a clip, confirm the player's consent, and
watch the detected joints on the video next to the five angles. You can download
the numbers as CSV files or delete the clip and its results. If the browser cannot
play the original codec, use the frame controls to review locally decoded images
with the same skeleton and estimates.

The website only works on the computer that runs it. Clips and results are saved in
`data/web/`. Use `--port 8001` if port 8000 is busy.

The example photo is by Eji Pahaganas, The Technologian.

## Analyse a clip in the terminal

```
uv run freethrow analyze path/to/clip.mp4 --hand right
```

Use `--hand left` for a left-handed shooter, and `--fps 30` to downsample a
60 FPS clip. The first run downloads the MediaPipe model.

Each run saves these files in its own folder inside `outputs/`:

| File | Contents |
|---|---|
| `overlay.mp4` | The clip with the detected joints and angles drawn on it |
| `keypoints.csv` | Every detected joint with its raw confidence |
| `measurements.csv` | Angles per frame; `NA` when a joint is missing or uncertain |
| `run.json` | Run ID, source checksum, checkpoint, shooting hand and analysis settings |

The "Measured" percentage printed at the end is how often the model gave a value.
It is not accuracy.

## Compare with hand labels

```
uv run freethrow template path/to/clip.mp4 --annotator A --hand right
uv run freethrow agree data/labels/<clip name>/A.csv data/labels/<clip name>/B.csv
uv run freethrow compare outputs/<run folder> data/labels/<clip name>/final.csv --reviewed-version pilot-v1
```

`template` makes the file to fill in, `agree` checks two annotators against each
other, and `compare` checks the model against the settled labels. See the
[labelling guide](docs/LABELLING.md) for the steps in between.

## For team members

Start with [docs/START_HERE.md](docs/START_HERE.md) for the code guide, build order
and open questions for our adviser.

**Never commit participant videos or data.** Git ignores `.mp4` and `.mov` files and
the `data/` and `outputs/` folders, but check before every commit.

## Built with

Python, [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker),
[OpenCV](https://opencv.org/), [NumPy](https://numpy.org/) and
[FastAPI](https://fastapi.tiangolo.com/)

### Web reference evaluation and model comparison

To enable both pretrained models with Python 3.12, run `uv sync --locked --extra movenet`
and `uv run --locked --extra movenet freethrow web`. The model files download on first
inference. Rehearse each selected model before offline use. Each selection creates a
separate local run and copy of the clip. Use coded filenames and a controlled workstation.

Choose the actual hand, camera view, models and sampling rate. From **Clips**, open
**Annotate plain frames** before inspecting any model results. Each annotator chooses
original frames for the four phases and clicks visible shooting-side joints. Use **Use
this frame** to retain a phase with no visible joints. Save separate coded versions.
The plain-frame screen shows only that annotator's current marks.

Compare two independent versions and have a reviewer settle the frames and points.
Download the CSV, preserve its identity columns and import the settled CSV as a
**Reviewed reference**. Every import creates a new version. Choose it for evaluation
and optionally select other compatible completed runs. The source checksum, hand and
view must match for multi-run comparison. For different camera views, evaluate each
recording with its own independent labels. Reports can compare different sampling
rates on the same source and retain both coverage denominators.

Read common-pair MAE, RMSE and signed bias together with each model's coverage and
sample size. Keypoint error is a distance in pixels. Download paired rows, summary
CSV and the JSON with checkpoints, settings and reference version. Use the print
button for a printable report or the browser's Save as PDF option. Reviewer codes
are declarations on this local computer. A single clip cannot establish a model
recommendation or a population accuracy result.
