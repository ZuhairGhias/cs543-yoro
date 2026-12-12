"""Local track diagnostics on annotated frames (not the official ICDAR scorer)."""

from collections import Counter, defaultdict

from .baselines import normalize_text
from .overlap import greedy_pairs, polygon_iou


def match_frame(annotations, predictions):
    """Match each annotation to at most one predicted box in this frame."""
    candidates = []
    for gt in annotations:
        for track_id, box in predictions:
            overlap = polygon_iou(gt, box)
            if overlap >= 0.5:
                candidates.append((overlap, gt.track_id, track_id))
    return greedy_pairs(candidates)


def score_tracks(tracks, annotations, labeled_frames, references, readings=None):
    gt_by_frame, pred_by_frame = defaultdict(list), defaultdict(list)
    gt_lengths, pred_lengths = Counter(), Counter()
    for item in annotations:
        gt_by_frame[item.frame_index].append(item)
        gt_lengths[item.track_id] += 1
    for track in tracks:
        for crop in track.crops:
            if crop.box.frame_index in labeled_frames:
                pred_by_frame[crop.box.frame_index].append((track.track_id, crop.box))
                pred_lengths[track.track_id] += 1

    hits = Counter()
    for frame, predictions in pred_by_frame.items():
        hits.update(match_frame(gt_by_frame[frame], predictions))

    candidates = []
    for (g, p), count in hits.items():
        agreement = count / (gt_lengths[g] + pred_lengths[p] - count)
        if agreement >= 0.5:
            candidates.append((agreement, g, p))
    matches = dict(greedy_pairs(candidates))
    readable_matches = {g: p for g, p in matches.items() if g in references}
    n_gt, n_pred, n_hits = sum(gt_lengths.values()), sum(pred_lengths.values()), sum(hits.values())
    result = {
        "labeled_frames": len(labeled_frames),
        "gt_boxes": n_gt, "predicted_boxes_on_labeled_frames": n_pred, "matched_boxes": n_hits,
        "box_recall": n_hits / n_gt if n_gt else None,
        "box_precision": n_hits / n_pred if n_pred else None,
        "all_gt_tracks": len(gt_lengths), "matched_tracks": len(matches),
        "unmatched_predicted_tracks_on_labeled_frames": len(pred_lengths) - len(matches),
        "readable_gt_tracks": len(references), "matched_readable_tracks": len(readable_matches),
        "readable_tracks_with_any_matched_box": len({g for g, _ in hits if g in references}),
    }
    if readings is not None:
        correct = sum(normalize_text(readings[p] or "") == normalize_text(references[g])
                      for g, p in readable_matches.items())
        result.update(correctly_read_tracks=correct,
                      word_recall=correct / len(references) if references else None)
    return result
