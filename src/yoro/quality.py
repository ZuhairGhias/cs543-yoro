from .types import Recognizer, TextTrack, TrackPrediction, WordCrop


def score_crop(crop: WordCrop) -> float:
    # TODO(Zuhair): Follow YORO section 3.3.1. Use decoder features
    # from correctly recognized training crops to estimate teacher
    # templates and generate similarity targets. Train a student
    # that scores a crop without running the OCR decoder at inference.
    raise NotImplementedError("Train and load the student quality scorer.")


def recognize_once(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    # TODO(Zuhair): Score the crops, select the best one, and call OCR
    # once. Handle empty tracks using the same convention as the baselines.
    raise NotImplementedError("Select the best crop before calling OCR.")
