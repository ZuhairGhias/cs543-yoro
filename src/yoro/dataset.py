from pathlib import Path

from .types import TextTrack, TrackKey


def load_icdar_tracks(
    dataset_root: Path, split: str
) -> tuple[tuple[TextTrack, ...], dict[TrackKey, str]]:
    # TODO(Youngdae): Read ICDAR 2015 video annotations, rectify the
    # annotated word crops, and group by video and track ID. Return
    # scorable tracks with their reference transcripts kept separate.
    raise NotImplementedError("Load annotated ICDAR 2015 text tracks.")
