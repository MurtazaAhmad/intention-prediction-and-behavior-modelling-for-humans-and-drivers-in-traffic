"""Extract numerical features from raw PIE/JAAD annotations."""
import numpy as np
from typing import Any

# Image dimensions for normalisation (PIE/JAAD standard)
IMG_W = 1920
IMG_H = 1080
MAX_SPEED = 120.0  # km/h
MAX_LANES = 6

def extract_bb_features(bboxes: list[list[float]], img_w: int = IMG_W, img_h: int = IMG_H) -> np.ndarray:
    """
    Convert raw bounding boxes to normalised features with velocity.
    Returns np.ndarray [T,8]
    """
    # Convert and validate input to a NumPy array for vectorised ops
    bboxes = np.array(bboxes, dtype=np.float32)  # [T, 4]
    if bboxes.ndim != 2 or bboxes.shape[1] != 4:
        raise ValueError("bboxes must be list of [x1,y1,x2,y2]")

    # Compute center coordinates and width/height from corner format
    cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
    cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
    w = bboxes[:, 2] - bboxes[:, 0]
    h = bboxes[:, 3] - bboxes[:, 1]

    # Normalise by image dimensions so values are in [0,1]
    cx_norm = cx / img_w
    cy_norm = cy / img_h
    w_norm = w / img_w
    h_norm = h / img_h

    # Compute frame-to-frame deltas (velocity-like signals)
    delta_cx = np.diff(cx_norm, prepend=cx_norm[0])
    delta_cy = np.diff(cy_norm, prepend=cy_norm[0])
    delta_w = np.diff(w_norm, prepend=w_norm[0])
    delta_h = np.diff(h_norm, prepend=h_norm[0])

    # Stack into the final feature tensor [T, 8]
    features = np.stack([cx_norm, cy_norm, w_norm, h_norm,
                         delta_cx, delta_cy, delta_w, delta_h], axis=-1)
    return features


def extract_ego_features(speeds: list[float], max_speed: float = MAX_SPEED) -> np.ndarray:
    # Normalise speeds and compute acceleration (first-order diff)
    speeds = np.array(speeds, dtype=np.float32)
    if speeds.ndim != 1:
        raise ValueError("speeds must be 1D list/array")
    speed_norm = speeds / max_speed
    accel = np.diff(speed_norm, prepend=speed_norm[0])
    return np.stack([speed_norm, accel], axis=-1)


def extract_ego_features_jaad(motion_labels: list[str]) -> np.ndarray:
    motion_to_speed = {
        "stopped": 0.0,
        "moving_slow": 0.3,
        "moving_fast": 0.7,
        "decelerating": 0.4,
        "accelerating": 0.6,
    }
    # Map categorical motion labels to a coarse speed proxy and compute delta
    speeds = np.array([motion_to_speed.get(m, 0.3) for m in motion_labels], dtype=np.float32)
    accel = np.diff(speeds, prepend=speeds[0])
    return np.stack([speeds, accel], axis=-1)


def extract_context_features(sample: dict[str, Any]) -> np.ndarray:
    # Extract static scene-level context features and pack into a vector.
    crosswalk = float(sample.get("crosswalk", 0))
    tl = sample.get("traffic_light", 0)
    tl_none = float(tl == 0)
    tl_red = float(tl == 1)
    tl_green = float(tl == 2)
    intersection = float(sample.get("intersection", 0))
    # Normalise lane count to [0,1]
    lanes_norm = float(sample.get("num_lanes", 2)) / MAX_LANES
    is_night = float(sample.get("time_of_day", "day") == "night")
    return np.array([crosswalk, tl_none, tl_red, tl_green, intersection, lanes_norm, is_night], dtype=np.float32)


def extract_action_features(actions: list[str]) -> np.ndarray:
    # Convert textual action annotations into binary indicator features per frame
    features = []
    for a in actions:
        is_walking = float("walk" in a.lower())
        is_standing = float("stand" in a.lower())
        is_looking = float("look" in a.lower())
        features.append([is_walking, is_standing, is_looking])
    return np.array(features, dtype=np.float32)


def create_sample(
    raw_sample: dict[str, Any],
    obs_len: int = 15,
    dataset: str = "pie"
) -> dict[str, np.ndarray] | None:
    bboxes = raw_sample.get("bbox", [])
    if len(bboxes) < obs_len:
        return None
    bboxes_window = bboxes[-obs_len:]
    bb_features = extract_bb_features(bboxes_window)
    if dataset == "pie":
        speeds = raw_sample.get("ego_speed", [0.0] * len(bboxes))
        ego_features = extract_ego_features(speeds[-obs_len:])
    else:
        motions = raw_sample.get("vehicle_motion", ["moving_slow"] * len(bboxes))
        ego_features = extract_ego_features_jaad(motions[-obs_len:])
    context = extract_context_features(raw_sample)
    actions = raw_sample.get("action", ["walking"] * len(bboxes))
    action_features = extract_action_features(actions[-obs_len:])
    cross_labels = raw_sample.get("cross", [0])
    label = int(any(c == 1 for c in cross_labels))
    intention_prob = raw_sample.get("intention_prob", float(label))
    tte = raw_sample.get("tte", 0)
    return {
        "bb_seq": bb_features,
        "ego_speed_seq": ego_features,
        "context": context,
        "action_seq": action_features,
        "label": label,
        "intention_prob": intention_prob,
        "tte": tte,
        "ped_id": raw_sample.get("ped_id", ""),
        "video_id": raw_sample.get("video_id", ""),
    }
