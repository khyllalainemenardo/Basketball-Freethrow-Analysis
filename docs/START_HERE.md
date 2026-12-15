# Start here

## The whole project in one line

video → pose model → joints → angles → **compare with human labels** → error report

Every step now works for one model and one label file. The comparison is the
actual research, so make it solid before adding more to the website.

## Where things are

| File | What it does | Requirement |
|---|---|---|
| `freethrow/video.py` | Reads clips, keeps original frame numbers, 60 → 30 FPS | FR-04, NFR-P04 |
| `freethrow/adapters/` | One file per pose model | FR-10, FR-11 |
| `freethrow/pose.py` | Joint format shared by all models | FR-11 |
| `freethrow/measurements.py` | Angle formulas | FR-12, NFR-R04 |
| `freethrow/metrics.py` | MAE, RMSE, bias, NME, coverage | FR-13 to FR-15 |
| `freethrow/labels.py` | Label template, and reading labels back | FR-07 |
| `freethrow/agreement.py` | Differences between two annotators | FR-09, partly |
| `freethrow/compare.py` | Matches labels with model results and reports errors | FR-13 to FR-15 |
| `freethrow/run.py` | Runs a model on one clip and saves the results | FR-10, FR-11 |
| `freethrow/cli.py` | The terminal commands | – |
| `freethrow/web/` | The website: `server.py` (addresses), `jobs.py` (clips and progress), `static/` (the page) | FR-03 and FR-10, partly |

Read `measurements.py` and its tests first. Everyone should be able to explain
these formulas in the defense.

## Build order

1. **Record a test clip of a team member.** Side view, 60 FPS, tripod, whole body
   visible. Run it and watch `overlay.mp4`.
2. **Label that clip by hand.** Two members do this separately, following the
   [labelling guide](LABELLING.md).
3. **Check and compare.** Run `agree` on the two files, settle the differences, then
   run `compare` and show the adviser. Reviewer decisions and locking (the rest of
   FR-09) come next.
4. **Add a second model.** Copy the structure of `mediapipe_pose.py` and register
   it in `ADAPTERS` in `run.py`. Then add the others one at a time.
5. **Add the database to the website** (SQLite): participants, consent, trials.
   FR-01 to FR-06.
6. **Add the annotation page**, two-annotator agreement and locking. FR-07 to FR-09.
7. **Add batch runs, the evaluation dashboard and exports.** FR-10, FR-16 to FR-18.

Steps 1 to 4 can be split up: recording protocol, labelling, reference locking,
and one model adapter each.

## Lesson from our first run: confidence is not accuracy

On a 30 FPS side-view clip, MediaPipe produced every angle in 100% of frames. But
when checked by eye, its right-arm points sat on the **other arm** for several
frames around release, with confidence of about 0.93 to 0.96. A threshold does not
catch this.

- Always watch the overlay.
- Never call the "Measured" percentage accuracy.
- Consider reporting wrong-arm errors as their own category.

## Questions to settle with the adviser

1. **Normalized elbow height (NFR-R04).** Coded as the SRS states: (image floor
   line y − elbow y) ÷ standing height in the image, both entered at evaluation.
   Still to agree with the PE expert: which calibration frame to measure them on,
   and whether the SDD 2.1 wording ("protocol-defined image scale") should name
   the floor line too.
2. **Wrist and ankle angles.** The proposal includes them, but FR-07 labels only six
   joints. A wrist angle needs a hand point and an ankle angle needs a foot point.
   MediaPipe has both. Models using the standard 17 COCO joints, such as MoveNet
   and the standard YOLO-Pose, have neither. FR-07 needs extra points, or these
   angles need to be reported for fewer models.
3. **Release frame at 30 FPS.** Dropping every second frame of a 60 FPS clip can
   remove the labelled release frame. Choose a rule before testing, such as using
   the nearest kept frame and reporting the offset.
4. **Confidence threshold.** The default of 0.5 is a placeholder. Set it per model
   using pilot clips only, then freeze it.
5. **Licences.** Check each model's licence before adding it. Ultralytics YOLO is
   AGPL-3.0, which affects how our code can be shared.
