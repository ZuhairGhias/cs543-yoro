# CS 543: Recognize once or vote across frames?

Group 2 reimplementation of the text recommender from *You Only Recognize
Once* (YORO, Cheng et al., ACM MM 2019) on ICDAR 2015 Text in Videos. A small
CNN scores every crop of a tracked word, and only the best-scored crop is sent
to a fixed TRBA recognizer. It is compared with reading the first crop,
majority voting (HFP) and maximum recognizer confidence (PCW).

## Setup

```bash
uv sync --locked --extra ocr
```

The first OCR call downloads TRBA through `torch.hub` from `baudm/parseq`.
If `torch.hub` cannot reach GitHub, clone the repository and point
`YORO_PARSEQ_REPO` at the clone.

Models in `models/`: `frozen_east_text_detection.pb` (EAST, needs OpenCV 4)
and `DB_IC15_resnet18.onnx` (DB, OpenCV text-detection sample).

## Data

Put the ICDAR 2015 Challenge 3 training ZIP (MP4 + `_GT.xml`) somewhere and run

```bash
uv run python scripts/prepare_icdar_video.py --split train ch3_train.zip
```

This writes `data/icdar2015-video/train/{videos,annotations,manifest.json}`.

## Annotated-track experiment (minimum goal)

```bash
export YORO_PARSEQ_REPO=...   # optional
# 1. Hold out the last 5 videos (sorted IDs) and run the baselines
uv run python scripts/run_baselines.py --held-out 5 --cache-ocr
# 2. Teacher targets on the 20 training videos (TRBA decoder features)
uv run python scripts/generate_teacher_targets.py
# 3. Train the student (L1 loss, YORO eq. 7)
uv run python scripts/train_student.py --epochs 10
# 4. Evaluate all policies on the held-out videos
uv run python scripts/run_baselines.py --student-checkpoint checkpoints/student.pt --cache-ocr
```

`run_baselines.py` reports word accuracy (RCR), QSHR and OCR calls per track
on all held-out tracks, on the paper's test subset (tracks with at least two
quality labels) and on its "extreme" subset (at most 40% HIGH crops).

## Detected boxes and predicted tracks (stretch goal)

```bash
# Detect + track one held-out video (sources: db-onnx, east, gt-boxes, gt-tracks)
uv run python scripts/run_video_tracks.py --source db-onnx \
    --video data/icdar2015-video/train/videos/video_51_7_4.mp4 \
    --annotations data/icdar2015-video/train/annotations/video_51_7_4.xml \
    --output runs/db-onnx/video_51_7_4
# Selector vs voting on those detections, grouped by annotated identity
uv run python scripts/compare_tracks.py --tracks runs/db-onnx --output runs/db_annot.json --annotated-ids --batched
# ... or by the predicted tracks
uv run python scripts/compare_tracks.py --tracks runs/db-onnx --output runs/db_pred.json --batched
```

Analysis used in the report (all read `checkpoints/student.pt` and the saved split):

```bash
uv run python analysis/selection_analysis.py      # per-crop readings, scores, heuristics -> results/selection_analysis.json
uv run python analysis/summarize_selection.py     # policy accuracies, oracle, correlations
uv run python analysis/end_to_end.py --tracks runs/db-onnx --output results/e2e_db_overlap.json   # YORO PRE_s/REC_s/F
uv run python analysis/end_to_end.py --tracks runs/db-onnx --tracker appearance --output results/e2e_db_appearance.json
uv run python analysis/demo_video.py --video video_51_7_4 --tracks runs/db-onnx --output demo.mp4
```

`--source dbnet` and `--source ppocr` run the MMOCR DBNet checkpoint and the
IREE-compiled PP-OCRv6 detector used in the team's GPU runs; they need those
weights, which are not in this repository.

## Layout

| Path | Contents |
|---|---|
| `src/yoro/dataset.py` | ICDAR XML parsing, rectified crops, references, video splits |
| `src/yoro/crops.py` | corner ordering and crop helpers |
| `src/yoro/recognition.py` | TRBA / PARSeq OCR, decoder features for the teacher |
| `src/yoro/teacher.py` | YORO teacher template and cosine targets (eqs. 5-6) |
| `src/yoro/student.py` | student CNN |
| `src/yoro/quality.py` | recognize-once policy |
| `src/yoro/baselines.py` | first crop, majority vote (HFP), max confidence (PCW) |
| `src/yoro/evaluation.py` | RCR, QSHR, paper subsets |
| `src/yoro/east_baseline.py`, `db_onnx.py`, `report_detectors.py` | detectors |
| `src/yoro/overlap.py`, `tracking.py` | IoU tracker; appearance + Hungarian tracker |
| `src/yoro/track_evaluation.py` | whole-track matching and word recall |
| `src/yoro/spotting_eval.py` | YORO's sequence-level PRE_s / REC_s / F (eqs. 13-14) |
| `analysis/` | scripts behind the report's tables and figures |
| `outputs/` | animated examples, final report, demo videos, result files |

Run the tests with `uv run python -m pytest tests`.
