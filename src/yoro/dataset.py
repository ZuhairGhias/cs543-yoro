"""Load annotated ICDAR 2015 Text in Videos tracks as rectified word crops.

Expected layout (written by ``scripts/prepare_icdar_video.py``)::

    <dataset_root>/<split>/videos/video_10_1_1.mp4
    <dataset_root>/<split>/annotations/video_10_1_1.xml

Each XML file lists frames; each frame lists word objects with a track ID,
a transcription, a quality label, and four corner points.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .types import Quadrilateral, TextBox, TextTrack, TrackKey, WordCrop

# Transcriptions that mark unreadable text in ICDAR annotations.
DONT_CARE = frozenset({"", "###", "##DONT#CARE##"})

# XML frame IDs are assumed to start at 1 (the first decoded frame is ID 1),
# as in the official YORO data lists. Check this on the real data: if the
# annotated boxes look shifted by one frame, change this to 0.
FRAME_ID_BASE = 1

CROP_HEIGHT = 32
MAX_CROP_WIDTH = 320


@dataclass(frozen=True)
class WordAnnotation:
    frame_index: int  # frame ID as written in the XML
    track_id: str
    corners: Quadrilateral
    transcription: str
    quality: str  # "LOW", "MODERATE", "HIGH", or "" when missing


def _attr(element: ET.Element, name: str, default: str = "") -> str:
    """Read an attribute without depending on its letter case."""
    for key, value in element.attrib.items():
        if key.lower() == name.lower():
            return value
    return default


def _children(element: ET.Element, tag: str) -> list[ET.Element]:
    return [child for child in element if child.tag.lower() == tag.lower()]


def parse_annotation_xml(path: Path) -> list[WordAnnotation]:
    """Parse one ICDAR 2015 video ground-truth XML file."""
    root = ET.parse(path).getroot()
    annotations = []
    for frame in root.iter():
        if frame.tag.lower() != "frame":
            continue
        frame_index = int(_attr(frame, "ID"))
        for obj in _children(frame, "object"):
            points = _children(obj, "Point")
            if len(points) != 4:
                continue  # skip malformed boxes
            corners = tuple(
                (float(_attr(p, "x")), float(_attr(p, "y"))) for p in points
            )
            annotations.append(
                WordAnnotation(
                    frame_index=frame_index,
                    track_id=_attr(obj, "ID"),
                    corners=corners,  # type: ignore[arg-type]
                    transcription=_attr(obj, "Transcription").strip(),
                    quality=_attr(obj, "Quality").upper(),
                )
            )
    return annotations


def rectify_crop(
    frame: np.ndarray, corners: Quadrilateral, height: int = CROP_HEIGHT
) -> np.ndarray | None:
    """Warp an annotated quadrilateral into an upright word image.

    Corners are first put in clockwise order from the top-left
    (``crops.order_quad``): many ICDAR boxes are annotated counter-clockwise,
    which would otherwise mirror the word. The crop keeps its aspect ratio at
    a fixed height. Returns None for degenerate boxes.
    """
    from .crops import order_quad

    src = np.asarray(order_quad(corners), dtype=np.float32)
    box_w = max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3]))
    box_h = max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1]))
    if box_w < 2 or box_h < 2:
        return None

    width = int(round(min(MAX_CROP_WIDTH, max(8, height * box_w / box_h))))
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (width, height), flags=cv2.INTER_CUBIC)


def _encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed.")
    return buffer.tobytes()


def _read_frames(video_path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode only the frames whose XML IDs are in ``wanted``."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Cannot open video {video_path}.")
    frames = {}
    frame_id = FRAME_ID_BASE
    last_needed = max(wanted, default=FRAME_ID_BASE - 1)
    try:
        while frame_id <= last_needed:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_id in wanted:
                frames[frame_id] = frame
            frame_id += 1
    finally:
        capture.release()

    missing = wanted - frames.keys()
    if missing:
        print(
            f"Warning: {video_path.name}: {len(missing)} annotated frames were not "
            f"decoded (last decoded ID {frame_id - 1}, largest annotated ID "
            f"{last_needed}). Check FRAME_ID_BASE.",
            file=sys.stderr,
        )
    return frames


def _reference_text(transcriptions: Iterable[str]) -> str | None:
    """Most common readable transcription; ties go to the earliest one."""
    votes = Counter(t for t in transcriptions if t not in DONT_CARE)
    return votes.most_common(1)[0][0] if votes else None


def load_icdar_tracks(
    dataset_root: Path,
    split: str,
    *,
    video_ids: Sequence[str] | None = None,
    min_crops: int = 1,
    include_dont_care: bool = True,
) -> tuple[tuple[TextTrack, ...], dict[TrackKey, str]]:
    """Load scorable word tracks and their reference transcripts.

    Tracks whose words are all don't-care are dropped, because they have
    no reference transcript. Inside a readable track, don't-care crops
    (frames where the word is unreadable) are kept by default: a real
    detector and tracker would also produce them, and the crop scorer
    should learn to avoid them. Pass ``include_dont_care=False`` to drop
    them. Crops keep source-frame coordinates; ``frame_index`` is the XML
    frame ID. Pass ``video_ids`` to load only those videos.
    """
    split_dir = Path(dataset_root) / split
    annotation_dir = split_dir / "annotations"
    video_dir = split_dir / "videos"
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"No annotations folder at {annotation_dir}.")

    wanted_ids = {v.lower() for v in video_ids} if video_ids is not None else None
    tracks: list[TextTrack] = []
    references: dict[TrackKey, str] = {}

    for xml_path in sorted(annotation_dir.glob("*.xml")):
        video_id = xml_path.stem.lower()
        if wanted_ids is not None and video_id not in wanted_ids:
            continue

        by_track: dict[str, list[WordAnnotation]] = defaultdict(list)
        for ann in parse_annotation_xml(xml_path):
            by_track[ann.track_id].append(ann)

        readable = {}
        for track_id, anns in by_track.items():
            reference = _reference_text(a.transcription for a in anns)
            if reference is not None:
                readable[track_id] = (reference, anns)
        if not readable:
            continue

        keep = lambda a: include_dont_care or a.transcription not in DONT_CARE
        needed = {a.frame_index for _, anns in readable.values() for a in anns if keep(a)}
        frames = _read_frames(video_dir / f"{video_id}.mp4", needed)

        for track_id, (reference, anns) in sorted(readable.items()):
            crops = []
            for ann in sorted(anns, key=lambda a: a.frame_index):
                if not keep(ann) or ann.frame_index not in frames:
                    continue
                image = rectify_crop(frames[ann.frame_index], ann.corners)
                if image is None:
                    continue
                crops.append(
                    WordCrop(TextBox(ann.frame_index, ann.corners), _encode_png(image))
                )
            if len(crops) >= min_crops:
                tracks.append(TextTrack(video_id, track_id, tuple(crops)))
                references[video_id, track_id] = reference

    return tuple(tracks), references


def list_video_ids(dataset_root: Path, split: str) -> list[str]:
    """Video IDs of a prepared split, from manifest.json without decoding video.

    Falls back to the annotation filenames when the manifest is missing.
    """
    split_dir = Path(dataset_root) / split
    manifest = split_dir / "manifest.json"
    if manifest.is_file():
        ids = json.loads(manifest.read_text(encoding="utf-8"))["video_ids"]
    else:
        ids = [p.stem for p in (split_dir / "annotations").glob("*.xml")]
    return sorted(v.lower() for v in ids)


def load_icdar_qualities(
    dataset_root: Path, split: str
) -> dict[tuple[str, str, int], str]:
    """Quality label per (video_id, track_id, frame_index), for QSHR."""
    qualities = {}
    for xml_path in sorted((Path(dataset_root) / split / "annotations").glob("*.xml")):
        video_id = xml_path.stem.lower()
        for ann in parse_annotation_xml(xml_path):
            qualities[video_id, ann.track_id, ann.frame_index] = ann.quality
    return qualities


def split_by_video(
    tracks: Sequence[TextTrack],
    references: Mapping[TrackKey, str],
    held_out_video_ids: Iterable[str],
) -> tuple[
    tuple[TextTrack, ...], dict[TrackKey, str], tuple[TextTrack, ...], dict[TrackKey, str]
]:
    """Split tracks so that no video appears on both sides."""
    held_out = {v.lower() for v in held_out_video_ids}
    train = tuple(t for t in tracks if t.video_id not in held_out)
    test = tuple(t for t in tracks if t.video_id in held_out)
    pick = lambda ts: {(t.video_id, t.track_id): references[t.video_id, t.track_id] for t in ts}
    return train, pick(train), test, pick(test)


def main() -> None:
    """Print a short summary: ``python -m yoro.dataset data/icdar2015-video train``."""
    root, split = Path(sys.argv[1]), sys.argv[2]
    tracks, references = load_icdar_tracks(root, split)
    crops = sum(len(t.crops) for t in tracks)
    videos = sorted({t.video_id for t in tracks})
    print(f"{split}: {len(videos)} videos, {len(tracks)} tracks, {crops} crops")
    for track in tracks[:5]:
        key = (track.video_id, track.track_id)
        print(f"  {key}: {len(track.crops)} crops, reference {references[key]!r}")


if __name__ == "__main__":
    main()
