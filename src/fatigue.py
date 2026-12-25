"""Decision-fusion logic: image class -> 3-level fatigue.

Rules from the project document:
    Level 0  Alert          : Open eyes + no_yawn
    Level 1  Mild Fatigue   : yawn
    Level 2  Severe Fatigue : Closed eyes

The dataset gives ONE label per image (an eye crop OR a mouth crop), so for a
single uploaded image we map its predicted class directly. When separate eye
and mouth probabilities are available (e.g. two crops of one video frame),
``fatigue_from_eye_mouth`` fuses them: closed eyes dominate (severe), else a
yawn means mild, else alert.
"""
from .config import CLASS_NAMES, FATIGUE_LEVELS

CLASS_TO_FATIGUE = {
    "Open": 0,
    "no_yawn": 0,
    "yawn": 1,
    "Closed": 2,
}

ADVICE = {
    0: "Driver is alert. Keep driving safely.",
    1: "Mild fatigue: yawning detected. Take a short break, drink water, get fresh air.",
    2: "Severe fatigue: eyes closed. Stop the vehicle safely and rest. Do not continue driving.",
}


def fatigue_from_class(class_name: str) -> dict:
    level = CLASS_TO_FATIGUE[class_name]
    return {"level": level, "label": FATIGUE_LEVELS[level], "advice": ADVICE[level]}


def fatigue_from_probs(probs) -> dict:
    """probs: sequence aligned with CLASS_NAMES."""
    idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    result = fatigue_from_class(CLASS_NAMES[idx])
    result["predicted_class"] = CLASS_NAMES[idx]
    result["confidence"] = float(probs[idx])
    return result


def fatigue_from_eye_mouth(eye_probs: dict, mouth_probs: dict,
                           closed_threshold: float = 0.50,
                           yawn_threshold: float = 0.50) -> dict:
    """Fuse separate eye-crop and mouth-crop predictions for one frame.

    eye_probs:   {"Open": p, "Closed": p}
    mouth_probs: {"no_yawn": p, "yawn": p}
    """
    if eye_probs.get("Closed", 0) >= closed_threshold:
        level = 2
    elif mouth_probs.get("yawn", 0) >= yawn_threshold:
        level = 1
    else:
        level = 0
    return {"level": level, "label": FATIGUE_LEVELS[level], "advice": ADVICE[level]}


def group_fatigue_curve(levels, frames_per_interval: int = 10):
    """Group a per-frame fatigue sequence into time intervals.

    Returns (interval_index, mean_level, dominant_level) lists. The mean
    shows the smooth Alert -> Mild -> Severe progression; the dominant
    (most common) level labels each interval.
    """
    import collections
    means, dominants = [], []
    for start in range(0, len(levels), frames_per_interval):
        chunk = list(levels[start:start + frames_per_interval])
        if not chunk:
            continue
        means.append(sum(chunk) / len(chunk))
        dominants.append(collections.Counter(chunk).most_common(1)[0][0])
    return list(range(len(means))), means, dominants
