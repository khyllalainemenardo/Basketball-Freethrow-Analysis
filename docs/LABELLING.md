# Labelling guide

Labels are the human answers that the models are compared with. Two members label
each clip **separately**, without looking at each other's file or at `overlay.mp4`.

## 1. Make your label file

```
uv run freethrow template path/to/clip.mp4 --annotator A
```

The second member uses `--annotator B`. Use coded names. This creates, inside
`data/labels/<clip name>/`:

- `frames/` – every frame as a picture, with nothing drawn on it
- `A.csv` – your empty label file, one row per shooting phase

## 2. Find the four frames

| Phase | Which frame |
|---|---|
| `lowest_knee_bend` | Knees are bent the most |
| `set` | Set position, before the arm starts to extend |
| `release` | First frame where the ball has left the shooting hand |
| `follow_through` | End of the follow-through |

Type the number from the picture's name: `frame_00033.jpg` is `33`.
**Agree on the exact meaning of `set` and `follow_through` with our PE expert
before labelling real data.**

## 3. Mark the joints

Open the picture in Paint and point at the centre of each joint on the
**shooting side**. Paint shows the position at the bottom left, for example
`231, 305px`. Type the first number in the `_x` column and the second in `_y`.
Zooming in is fine. Do not resize or crop the picture.

If you cannot see a joint well enough, type `NA` in both cells. Do not guess.

Save the file as CSV, not as an Excel workbook.

## 4. Compare

```
uv run freethrow analyze path/to/clip.mp4 --hand right
uv run freethrow compare outputs/<run folder> data/labels/<clip name>/A.csv
```

| Result | Meaning |
|---|---|
| `n` | How many key frames were compared |
| `MAE` | Average size of the error |
| `RMSE` | Like MAE, but large errors count more |
| `Bias` | Positive: the model measures too high. Negative: too low |
| `Coverage` | How many labelled frames the model gave a value for |

Details for every key frame are saved as `comparison_A.csv` in the run folder.

## Limits for now

- One clip has at most four key frames, so it checks the process. It is not a result.
- `compare` uses one label file. Checking A against B, settling differences and
  locking the final labels (FR-09) are not built yet.
- Normalized keypoint error is not reported until we choose the body-size scale.
- Release timing is not compared, because the model does not detect the release yet.
