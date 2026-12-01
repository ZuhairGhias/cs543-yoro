from collections.abc import Sequence

import numpy as np

from .baselines import normalize_text

def build_teacher_template(reference: str,readings: Sequence[tuple[str, np.ndarray]],) -> np.ndarray | None:
    expected_text = normalize_text(reference)
    correct_features = [
        features
        for text, features in readings 
        if features.size and normalize_text(text) == expected_text
    ]

    if not correct_features:
        return None
    
    max_steps = max(features.shape[0] for features in correct_features)
    padded_features = [
        np.pad(features, ((0, max_steps - features.shape[0]), (0, 0)))
        for features in correct_features
    ]
    return np.mean(padded_features, axis=0)

def build_teacher_targets(reference: str, readings: Sequence[tuple[str, np.ndarray]]) -> list[float | None]:
    template = build_teacher_template(reference, readings)
    
    if template is None:
        return [None] * len(readings)
    
    template_norm = np.linalg.norm(template)
    if template_norm == 0:
        return [None] * len(readings)
    
    targets = []
    for _, features in readings:
        feature_norm = np.linalg.norm(features)
        if feature_norm == 0:
            targets.append(None)
            continue

        shared_steps = min(template.shape[0], features.shape[0])
        dot_product = np.sum(template[:shared_steps] * features[:shared_steps])
        targets.append(float(dot_product / (template_norm * feature_norm)))

    return targets
    

    
