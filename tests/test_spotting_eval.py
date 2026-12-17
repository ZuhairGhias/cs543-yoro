from yoro.dataset import WordAnnotation
from yoro.spotting_eval import score_video
from yoro.types import TextBox, TextTrack, TrackPrediction, WordCrop

BOX = ((0.0, 0.0), (40.0, 0.0), (40.0, 10.0), (0.0, 10.0))
FAR = ((100.0, 100.0), (140.0, 100.0), (140.0, 110.0), (100.0, 110.0))


def gt(frame, tid, text, box=BOX):
    return WordAnnotation(frame, tid, box, text, "HIGH")


def pred(tid, frame, text, box=BOX):
    crop = WordCrop(TextBox(frame, box), b"")
    return TextTrack("v", tid, (crop,)), TrackPrediction(text, 1, crop)


def test_each_gt_stream_is_recalled_once_and_dont_care_is_ignored():
    annotations = [gt(1, "1", "EXIT"), gt(2, "1", "EXIT"), gt(3, "1", "EXIT"),
                   gt(2, "9", "###", FAR)]
    pairs = [pred("a", 2, "exit"), pred("b", 3, "exit"),  # fragment: 2nd one is a false positive
             pred("c", 2, "wrong", FAR),  # inside a don't-care box: ignored
             pred("d", 5, "exit")]  # outside the stream's frames
    tracks = [t for t, _ in pairs]
    predictions = {t.track_id: p for t, p in pairs}
    c = score_video(tracks, predictions, annotations)
    assert (c.recalled, c.ground_truth, c.detected) == (1, 1, 3)
    assert c.recall == 1.0 and abs(c.precision - 1 / 3) < 1e-9
