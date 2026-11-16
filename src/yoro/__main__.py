from .baselines import first_crop, majority_vote
from .evaluation import evaluate
from .types import OCRResult, TextBox, TextTrack, WordCrop


def fixture_track(track_id: str, readings: tuple[bytes, ...]) -> TextTrack:
    corners = ((0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (0.0, 1.0))
    crops = tuple(
        WordCrop(TextBox(frame_index, corners), reading)
        for frame_index, reading in enumerate(readings)
    )
    return TextTrack("fixture", track_id, crops)


def fixture_ocr(crop: WordCrop) -> OCRResult:
    # The synthetic payload is the stub recognizer's reading.
    return OCRResult(crop.image.decode("ascii"))


def main() -> None:
    tracks = (
        fixture_track("1", (b"EX1T", b"EXIT", b"EXIT")),
        fixture_track("2", (b"OPEN", b"OPEN", b"0PEN")),
    )
    references = {("fixture", "1"): "EXIT", ("fixture", "2"): "OPEN"}

    print("Synthetic demo (stub OCR)")
    for name, policy in (("First crop", first_crop), ("Majority vote", majority_vote)):
        metrics = evaluate(tracks, references, fixture_ocr, policy)
        print(
            f"{name}: word accuracy {metrics.word_accuracy:.0%}; "
            f"OCR calls per track {metrics.ocr_calls_per_track:.1f}"
        )


if __name__ == "__main__":
    main()
