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
| Reviewer decisions and agreement | Authenticated version history, immutable reviewed CSV, descriptive ICC(A,1) and Bland–Altman limits |
| MoveNet Lightning v4 | Optional, real inference and paired comparison verified |
| YOLO-Pose, RTMPose, RF-DETR Keypoint | Candidate models |
| Study, consent and trials | SQLite registry, locked protocol versions, consent withdrawal and original-frame segment selection |
| Annotation web page | Plain-frame annotation, versioned import and agreement |
| Website: add a clip, watch the joints, see the angles | Loopback workstation with role-based access |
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
uv sync --locked --extra movenet
uv run --locked --extra movenet pytest
```

## Start the study workstation

From the repository root, initialize coded accounts once using the local terminal.
Each command prompts privately for a password of at least 12 characters. Use
separate annotator accounts and assign a coach only to the intended trial.

```sh
uv run freethrow create-user researcher01 researcher
uv run freethrow create-user annotatorA annotator
uv run freethrow create-user annotatorB annotator
uv run freethrow create-user reviewer01 reviewer
uv run freethrow create-user coach01 coach
uv run --locked --extra movenet freethrow web
```

Open **http://127.0.0.1:8000/workstation.html**. The first initialization creates
`data/web.sqlite3` with foreign keys. Videos, annotations and immutable report
files live under `data/web/`. Existing file-only runs remain accessible to the
researcher. Study summaries use registered trials. The workstation's OS account
controls direct access to CLI commands, the database and files.

1. Create a study configuration with a protocol description, views, FPS options
   and model cutoffs. Lock the version. Future changes require a new version.
2. Register the coded participant, shooting hand, cohort and actual signed consent
   date. Create a trial with its outcome, locked version and optional coach.
3. Open the upload page. Select the trial, model, matching settings and source
   frame interval. Preview the clip and confirm eligibility. Each trial/view
   accepts one source identity. Additional models can reuse that recording.
4. Each annotator signs in separately, opens a task and marks plain source frames.
   The reviewer compares their versions, selects the agreement and records the
   reason when importing a reviewed CSV. The researcher evaluates and exports.
5. Open the study results table to inspect condition-specific counts and
   participant-balanced error. Coaches sign in to read assigned individual reports.
   The research JSON and raw video remain researcher-only except for original
   frames and reference CSVs available in the appropriate annotation/review roles.

Sign out at the workstation before switching users. The app uses a salted
PBKDF2-SHA256 password verifier and an expiring, server-revocable session in
an HttpOnly, SameSite=Strict cookie. The supported server binds to loopback HTTP.
Use a private OS account and restrict access to local data and backups.

### Offline backup and recovery

Stop the server first. Use previously unused destination directories.

```sh
uv run freethrow backup data/web /private/path/to/new-backup
uv run freethrow restore /private/path/to/new-backup /private/path/to/new-restore
uv run --locked --extra movenet freethrow web --root /private/path/to/new-restore/web
```

Backups contain restricted recordings and password verifiers. Restore checks the
manifest, SQLite integrity and foreign keys. Sessions are cleared in the copy.
Restoring an older backup can reintroduce records subsequently withdrawn. Reconcile
consent and retention decisions before enabling access.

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

### Biomechanical assessment

On a side-view clip, step through the shooting-arm overlay to inspect the elbow,
wrist and index fingertip. Projected wrist bend is unsigned: a straight
elbow–wrist–index chain is 0°. Bent fingers can change this estimate. MoveNet,
older runs without a hand point, other views and hidden points display NA.
Annotators can mark the index on plain original frames. Existing six-joint CSVs
remain readable. The separate Hands feasibility CLI uses the index knuckle
(MCP) and its results have a different anatomical definition.

For normalized elbow height (SRS NFR-R04), enter two calibration values at
evaluation, both in original-source pixels: the participant's standing height in
the image, and the image floor line (the y position of the floor under the
shooter's feet, counted from the top of the frame). Measure both on a
predeclared calibration frame and record them in the study protocol. The value
is (floor line y − elbow y) ÷ standing height: the elbow's height above the
floor as a share of standing height, so 1.0 is level with the top of the head.
Leave either field blank if no valid calibration exists, and the measure is
reported as NA. All compared model runs use the same calibration, so the floor
line cancels out of the estimate-minus-reference error.

The experimental release rule uses three consecutive sampled frames. The wrist
must rise above the shoulder and the elbow must reach at least 150° after
extending by at least 5°, then decrease. Exactly one qualifying peak supplies
the estimate. Zero or multiple peaks give NA. These are provisional software
thresholds. Compare the candidate with an independently reviewed release frame
in the timing export, including signed and absolute error at source FPS.

A researcher can open **Coach report** from a saved evaluation or download
the phase observations and event timing as CSV. The research JSON includes the
scale, measurement definitions, range version, settings and reviewed labels'
identity. Every new evaluation creates a separate snapshot.

#### Optional literature ranges

On the local workstation, the operator can provision the secret environment
variable `FREETHROW_RANGE_IMPORT_KEY` before starting the server. Share it
privately with designated range importers. Without a key, uploads of ranges are
disabled. The rest of the local app uses its existing workstation access model.

Use **Approved reference ranges** to upload an angular-range CSV. Its header is:

```csv
metric,phase,view,min_deg,max_deg,source,citation,approval_code,approved_at,notes,definition,unit,status
```

Use a cited table or passage and record its constraints in `notes`. Use the
metric definition shown in the research JSON, original event, camera view,
`deg`, and review status (`draft` or `approved`). For a single published value,
use equal limits. The compact legacy CSV implies the selected metric's app
definition, degrees and importer-declared approval. Check compatibility before
importing it. Drafts and mismatched definitions, units, phases or views do not
produce a literature comparison. A PE expert must establish applicability.
The software ships without approved ranges. A relevant study for expert review
is [Cabarkapa et al. (2023)](https://doi.org/10.3389/fspor.2023.1208915).

The [research export data dictionary](docs/DATA_DICTIONARY.md) covers units,
missing values, denominator definitions, participant weighting and report files.
