# CS 543 YORO

Can one OCR call per text track approach the word accuracy of reading every
crop? Start with annotated word tracks from ICDAR 2015 Text in Videos and
use the same recognizer and held-out videos for all policies.

[Animated examples and results](outputs/README.md) show how crop selection,
majority voting and track fragmentation affect the final reading.

## Run the tests

The unit tests use the OCR dependencies and run without ICDAR data or model weights.

```sh
uv run --locked --extra ocr python -m unittest discover -s tests
```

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
  starter experiment. The detector and tracker experiments are described below.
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

## Local EAST and tracking baseline

`scripts/run_video_tracks.py` accepts a video and writes track IDs and source-frame
quadrilaterals to `tracks.jsonl`, plus metrics to `summary.json`. Each mode uses
the shared word rectifier. The local tracker greedily associates quadrilaterals
by polygon IoU (minimum 0.3), one detection per track per frame. It can bridge
two missing frames. It has no appearance model or motion prediction.

The default weights are OpenCV's [320×320 ONNX export of EAST](https://huggingface.co/opencv/opencv_contribution/resolve/main/east_text_detection/east_text_detection_2026jul.onnx).
Pass the file with `--weights`, set `YORO_EAST_MODEL`, or place it at
`~/.cache/cs543-yoro/east_text_detection_2026jul.onnx`. Its SHA-256 is
`63f96881e90b81f3f0e7fd79dc705ead31276da70d3c7dca008ca28d3554883a`.
The runner letterboxes frames before detection and maps corners back to the source.
Confidence is 0.5 and rotated nonmaximum suppression uses 0.4.

From the checkout with the OCR environment active:

```sh
clip=video_51_7_4
split=data/icdar2015-video/train
for source in gt-tracks gt-boxes east; do
    python scripts/run_video_tracks.py --source "$source" \
        --video "$split/videos/$clip.mp4" --annotations "$split/annotations/$clip.xml" \
        --student-checkpoint checkpoints/student.pt --output "results/$clip/$source"
done
```

`gt-tracks` uses annotated boxes and IDs. `gt-boxes` supplies only annotated
boxes to the tracker. `east` detects and links from pixels; annotations are
optional and only used for scoring. Omit the checkpoint to run without OCR.
With a checkpoint, the runner reads one crop per output track, including tracks
that turn out to be unreadable. Labeled OCR runs require a held-out video
listed in the checkpoint.

These are local diagnostics. On XML-labeled frames, boxes match one-to-one at
polygon IoU ≥ 0.5, greedily by largest overlap. Track agreement is the number
of matching frames divided by (GT length + predicted length − matching frames).
Tracks match one-to-one at agreement ≥ 0.5. Box counts include unreadable
words. Word recall is the number of correctly read, matched tracks divided by
**all readable GT tracks**, so missed words stay in the denominator. Extra
predicted tracks are counted separately. Times cover extraction/tracking and
selector/OCR separately; they exclude evaluation and output serialization.

## Appearance tracking and recognition comparisons

Grant Zhao's appearance tracker uses grayscale and HSV features, center
displacement and Hungarian assignment. Use `--tracker appearance` with
`run_video_tracks.py` for the same metrics as the overlap baseline.
The report used `--tracker overlap`. With the OCR extra active, run:

```sh
python scripts/eval_tracking.py --data-dir data/icdar2015-video/train --videos video_51_7_4
python scripts/run_east_tracking.py --video data/icdar2015-video/train/videos/video_51_7_4.mp4 --render out/tracks.mp4
```

Set `YORO_EAST_MODEL` to the ONNX export linked above for OpenCV 5.
Grant's original [TensorFlow graph](https://github.com/ZuhairGhias/cs543-yoro/blob/887f3507d5a36200bf164b08805cf0bc7ac2f9d3/models/frozen_east_text_detection.pb)
uses OpenCV 4 and the 640-pixel long-side resize. The fixed ONNX export
uses the report's 320-pixel letterbox.

### DBNet experiment

Use the [MMOCR ResNet-18 ICDAR checkpoint](https://download.openmmlab.com/mmocr/textdet/dbnet/dbnet_resnet18_fpnc_1200e_icdar2015/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth)
as `models/dbnet.pth`. The loader checks its SHA-256. From the repo root,
after training the student and activating the OCR environment:

```sh
split=data/icdar2015-video/train
for clip in video_51_7_4 video_52_7_4 video_54_7_4 video_7_5_1 video_8_5_1; do
    python scripts/run_video_tracks.py --source dbnet --weights models/dbnet.pth \
        --video "$split/videos/$clip.mp4" --annotations "$split/annotations/$clip.xml" \
        --tracker overlap --output "results/dbnet/$clip"
done
python scripts/compare_tracks.py --tracks results/dbnet --annotated-ids --output results/serial.json
python scripts/compare_tracks.py --tracks results/dbnet --annotated-ids --batched --repeats 3 --output results/batched.json
python scripts/compare_tracks.py --tracks results/dbnet --output results/predicted.json
```

Use a new output filename for each comparison. The checkpoint specifies
the held-out videos. With `--annotated-ids`, only boxes matched one-to-one to
readable tracks at IoU >= 0.5 are grouped by reference ID. Otherwise the
runner keeps predicted identities and scores whole tracks. The denominator
includes missed words. The timer covers recognition and policy decisions
on already rectified crops, including scoring, with warm-up and synchronized
GPU calls. Voting can batch up to 64 crops within a track. OCR inputs count
individual images, even when they share a forward pass.

### Optional PP-OCRv6-small comparison

The [official ONNX export](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/tree/28fe5895c24fd108c19eb3e8479f4ab385fbfc62)
uses a separate ONNX and IREE CUDA toolchain. With `onnx`, `iree-import-onnx`
and `iree-compile` available, run
`python scripts/compile_ppocr.py inference.onnx models/ppocr --target sm_75`
for the RTX 2080 SUPER. Supply the appropriate target for other GPUs.
The inference environment needs `iree.runtime` with CUDA support.
Use `--source ppocr --weights models/ppocr` in the video loop and choose a
distinct output directory. The two supported input sizes are 736 by 992
and 736 by 1312 for the held-out videos.
