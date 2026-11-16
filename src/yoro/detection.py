from .types import TextBox


def detect_text(frame: bytes, frame_index: int) -> tuple[TextBox, ...]:
    # TODO(Grant): Connect EAST and map detections to source coordinates.
    # See YORO section 3.2 for flow-guided temporal aggregation.
    raise NotImplementedError("Connect the EAST detector.")
