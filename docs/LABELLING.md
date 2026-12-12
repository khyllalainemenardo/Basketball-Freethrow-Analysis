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

## 4. Check A against B

When both files are finished, and not before:

```
uv run freethrow agree data/labels/<clip name>/A.csv data/labels/<clip name>/B.csv
```

It shows the frames each person chose, how far apart the joints and angles are, and
a "To settle" list. Neither person is treated as correct.

- If two people chose **different frames**, their joints are not compared, because the
  player moved in between. Agree on the frame first. Then both label that frame again,
  separately.
- Add `--max-pixels` and `--max-degrees` to flag large gaps. We have not chosen these
  limits yet. Choose them during the pilot and keep them fixed afterwards.
- Keep `A.csv` and `B.csv` as they were. If you need to label again, copy the old files
  somewhere safe first. The original disagreement is part of our results.

The reviewer then makes a third file, for example `final.csv`, with the settled
values. Use that one to compare with the model.

## 5. Compare with the model

```
uv run freethrow analyze path/to/clip.mp4 --hand right
uv run freethrow compare outputs/<run folder> data/labels/<clip name>/final.csv
```

| Result | Meaning |
|---|---|
| `n` | How many key frames were compared |
| `MAE` | Average size of the error |
| `RMSE` | Like MAE, but large errors count more |
| `Bias` | Positive: the model measures too high. Negative: too low |
| `Coverage` | How many labelled frames the model gave a value for |

Details for every key frame are saved as `comparison_final.csv` in the run folder.

## Limits for now

- One clip has at most four key frames, so it checks the process. It is not a result.
- `final.csv` is made by hand. Recording the reviewer's decisions and locking the
  final labels (the rest of FR-09) are not built yet.
- ICC is not calculated. It needs many players, not the four frames of one clip.
- Normalized keypoint error is not reported until we choose the body-size scale.
- Release timing is not compared, because the model does not detect the release yet.
