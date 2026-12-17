# Verification notes and changes (2026-12-17)

The uploaded repository was checked end to end on the 25 ICDAR 2015 Text in
Videos training clips (`ch3_train`), using a 20 / 5 video split (held out:
`video_51_7_4`, `52_7_4`, `54_7_4`, `7_5_1`, `8_5_1`). All 19 tests pass.

## Bugs fixed

1. **Mirrored and transposed crops (major).** 22,962 of the 44,955 readable
   ICDAR boxes (51%) list their corners counter-clockwise, and 44 in crossing
   order. `dataset.rectify_crop` warped corners in annotation order, so about
   half of all annotated crops were mirrored or transposed. `crops.order_quad`
   now sorts corners clockwise from the top-left, and `rectify_crop` always
   uses it. Effect on the 235 held-out tracks: first crop 20.4% -> 40.9%,
   majority vote 39.6% -> 69.8%; in `video_10_1_1`, tracks without any correct
   TRBA reading fell from 188/222 to 15/222, so the teacher gets far more labels.
   Detector boxes were already ordered and are unaffected.
2. **`uv sync` failed**: `pyproject.toml` names `README.md`, which did not
   exist. Added a README.
3. **Missing dependencies**: `scipy` (Hungarian tracker) and `pyclipper`
   (DBNet / PP-OCR post-processing) were not in the `ocr` extra.
4. **EAST could not load**: the lock resolved OpenCV 5, which cannot read the
   EAST `.pb` graph, and `east_baseline.default_weights()` pointed at a
   personal `~/.cache/...onnx` file. OpenCV is pinned to `>=4.8,<5` and the
   default is now `models/frozen_east_text_detection.pb` (or `YORO_EAST_MODEL`).
5. `generate_teacher_targets.py` only worked when the package was installed;
   it now adds `src/` to the path like the other scripts.

## Faithfulness changes

* Student loss is now L1 (YORO eq. 7) by default; `--loss mse` keeps the old
  behavior. Checkpoints record their training settings.
* Added the paper's PCW baseline (`baselines.max_confidence`, mean character
  probability) and QSHR / paper test subset / extreme subset
  (`evaluation.py`). Policies now report the crop they selected.
* `run_baselines.py` reports RCR, QSHR and OCR calls on all three subsets,
  can dump per-track predictions, and `--cache-ocr` reads each crop once.
* Added YORO's sequence-level end-to-end metric (`spotting_eval.py`).

## Additions

* `db_onnx.py` and `run_video_tracks.py --source db-onnx`: DB ResNet-18 through
  OpenCV DNN, runnable without the MMOCR checkpoint or a GPU.
* `analysis/`: scripts behind every number and figure in the final report.
* Tests for corner order, baselines/QSHR and the spotting metric.

## Results with the fixed code (CPU)

| Policy (235 held-out annotated tracks) | Word accuracy | OCR calls/track |
|---|---|---|
| First crop | 40.9% | 1 |
| Largest box | 60.9% | 1 |
| Student, recognize once (seed 0; 3 seeds: 62.0 +/- 4.0%) | 60.9% | 1 |
| PCW | 66.0% | 17.7 |
| Majority vote (HFP) | 69.8% | 17.7 |
| Oracle (any crop reads correctly) | 79.6% | - |

The full set of results is in `outputs/report/report.pdf` and
`outputs/results/`.
