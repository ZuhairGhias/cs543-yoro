from collections.abc import Sequence

from .types import TextTrack, WordCrop


def link_crops(video_id: str, crops: Sequence[WordCrop]) -> tuple[TextTrack, ...]:
    # TODO(Grant): Extract appearance features from crops. Use a match
    # threshold and Hungarian association between frames (YORO 3.3.2).
    # First use crops from annotated boxes, then from EAST predictions.
    raise NotImplementedError("Associate word crops across frames.")
