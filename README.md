# CS 543 YORO

Can one OCR call per text track approach the word accuracy of reading every
crop? Start with annotated word tracks from ICDAR 2015 Text in Videos and
use the same recognizer and held-out videos for all policies.

## Run the starter

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) from the
repo root. The project selects Python 3.12 and has no runtime dependencies.

```sh
uv sync --locked
uv run --locked python -m yoro
```

The demo uses synthetic tracks and a stub recognizer. You can also run it
with `PYTHONPATH=src python3 -m yoro` on Python 3.10 or newer.

## Prepare ICDAR 2015 Text in Videos

Sign in to the [official Challenge 3 downloads](https://rrc.cvc.uab.es/?ch=3&com=downloads)
and download the ZIPs containing the MP4 clips and matching XML annotations.
The same ZIP can contain both file types. Run the script once per labeled split.

```sh
uv run --locked python scripts/prepare_icdar_video.py --split train \
    /path/to/train-videos.zip /path/to/train-annotations.zip
```

Use `--split test` with the labeled test ZIPs if available. If you need
to hold out videos from the training data, record those IDs separately.
The split argument names the output folder, so keep archives from different
splits in separate invocations.

The script matches video IDs in filenames such as `Video_10_1_1.mp4`
and `Video_10_1_1_GT.xml`. It writes normalized filenames in
`data/icdar2015-video/<split>/videos/` and `annotations/`, and records
the source ZIP names, SHA-256 hashes, and video IDs in `manifest.json`.
Keep the manifest or its details with the experiment results. The script
refuses to overwrite a prepared split. For help, pass `--help`.

## Experiment

1. Split by video. Rectify the annotated quadrilaterals into word crops,
   group them by track ID, and keep reference transcripts separate.
2. Run first-crop OCR and OCR on every crop with majority voting.
3. Implement YORO's teacher targets and train a student crop scorer.
   On held-out tracks, score crops before OCR and recognize only the
   selected crop. Compare exact word accuracy and mean OCR calls per
   track. Include crop scoring when measuring runtime.
4. For the end-to-end stretch, run EAST, extract crops from its boxes,
   and link those crops into tracks. Feed the tracks to the same policies
   and use the paper's evaluation protocol for any direct comparison.

The starter evaluator compares words after normalizing case and whitespace.
Majority voting ignores blank readings and breaks ties using the earliest
reading. Report which text normalization is used with the results.

## Train and evaluate the student

With labeled ICDAR data prepared under the training split, run the following
from the repo root. The baseline command saves the held-out video IDs. The
teacher command writes training labels for the remaining videos.

```sh
uv run --locked --extra ocr python scripts/run_baselines.py --split train --held-out 5
uv run --locked --extra ocr python scripts/generate_teacher_targets.py
uv run --locked --extra ocr python scripts/train_student.py
uv run --locked --extra ocr python scripts/run_baselines.py --student-checkpoint checkpoints/student.pt
```

The student is a small CNN trained with mean squared error on teacher scores.
It reads 32-by-100 grayscale crops. Its checkpoint records the video split.
The last command evaluates all three policies on the checkpoint's held-out
videos and includes student scoring in the measured runtime.

## Layout and references

- [Team checklist](CHECKLIST.md)
- `src/yoro/types.py` defines the shared records and callable interfaces.
  Coordinates refer to the source frame and crop images are encoded bytes.
- `src/yoro/baselines.py` and `src/yoro/evaluation.py` implement the
  starter experiment. The detection, tracking, recognition, dataset, and
  quality modules have TODOs for the team.
- [YORO paper](https://arxiv.org/html/1903.03299) and
  [official implementation](https://github.com/hikopensource/DAVAR-Lab-OCR/tree/main/demo/videotext/yoro).
  Sections 3.2 and 3.3 describe the detector and text recommender. Section 5.3
  describes the baselines. The official implementation documents separate
  training steps for recognition, tracking, and quality scoring.
- [ICDAR Text in Videos](https://rrc.cvc.uab.es/?ch=3) and
  [DSText V2](https://zenodo.org/records/10010840), the fallback dataset if
  ICDAR access is delayed.
- [GoMatching++](https://github.com/Hxyz-123/GoMatching) reuses an image text
  spotter and matches text across nearby and earlier frames.
- [TraRA](https://github.com/trid2912/TraRA) combines evidence from several
  crops in a text track.
