"""Geometry and reaction selection, independent of MediaPipe and OpenCV."""

from dataclasses import dataclass, fields
from math import dist
from statistics import median

CONFIG = {
    "calibration_seconds": 1.0,
    "calibration_min_samples": 5,
    "confirm_frames": 5,
    "release_frames": 12,     # Consecutive neutral frames
    "hold_seconds": 0.30,
    "straight_cosine": 0.76,
    "curled_cosine": 0.55,
    "extended_reach": 1.10,
    "curled_reach": 1.05,
    "gesture_score": 0.50,    # Minimum recognizer score
    "gesture_fist_palm_width": 0.05,  # Fraction of camera image width
    "fist_palm_width": 0.06,   # Fraction of camera image width
    "fist_tip_radius": 0.90,   # In projected palm lengths
    "thumb_reach": 0.65,      # Thumb tip distance from the index MCP in palm lengths
    "axis_cosine": 0.80,
    "index_up_cosine": 0.70,  # Alignment with image up
    "gun_tip_gap": 0.75,       # In mean palm lengths
    "shush_x": 0.23,           # In face widths
    "shush_y": 0.19,
    "aside_min_x": 0.30,       # In face widths
    "aside_max_x": 1.40,       # In face widths
    "aside_max_y": 1.00,       # In face widths
    "face_ema_alpha": 0.35,    # Weight of each new frame
    "look_delta": 0.60,        # Eye-look blendshape score change (live: glances <= 0.47, side-eye 0.85-0.94)
    "iris_delta": 0.10,        # Fraction of eye width (live: glances <= 0.09, side-eye 0.13-0.18)
    "blink_threshold": 0.50,  # Mean blink blendshape score
    "point_tip_depth": 0.30,   # In projected palm lengths
    "laugh_jaw": 0.30,         # Jaw-open blendshape score change
    "laugh_smile": 0.25,       # Mean smile blendshape score change
    "shock_jaw": 0.44,
    "shock_wide": 0.38,
    "face_release_ratio": 0.82,
}

REACTIONS = ("neutral", "fist", "finger_guns", "um_actually", "shush", "side_eye", "shock", "point_laugh", "shaka")
PRIORITY = ("shush", "finger_guns", "shaka", "um_actually", "point_laugh", "fist", "shock", "side_eye")

FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),
    *((a, b) for finger in FINGERS.values() for a, b in zip(finger, finger[1:])),
)


@dataclass(frozen=True)
class Hand:
    landmarks: list[tuple[float, float, float]]
    gesture: str = "None"
    score: float = 0.0

    def recognized(self, gesture):
        return self.gesture == gesture and self.score >= CONFIG["gesture_score"]


def vector(start, end):
    return tuple(b - a for a, b in zip(start, end))


def cosine(a, b):
    length = dist(a, (0,) * len(a)) * dist(b, (0,) * len(b))
    return sum(x * y for x, y in zip(a, b)) / length if length else 0.0


def finger_shape(hand, finger):
    mcp, pip, dip, tip = (hand[i] for i in FINGERS[finger])
    first, second, third = vector(mcp, pip), vector(pip, dip), vector(dip, tip)
    bend = min(cosine(first, second), cosine(second, third))
    wrist_to_pip = dist(hand[0], pip)
    wrist_to_tip = dist(hand[0], tip)
    if bend >= CONFIG["straight_cosine"] and wrist_to_tip >= wrist_to_pip * CONFIG["extended_reach"]:
        return "extended"
    if bend <= CONFIG["curled_cosine"] and wrist_to_tip <= wrist_to_pip * CONFIG["curled_reach"]:
        return "curled"
    return "other"


def palm_size(hand):
    return max(dist(hand[0][:2], hand[9][:2]), dist(hand[5][:2], hand[17][:2]))


def fist_tip_ratio(hand):
    palm = palm_size(hand)
    if not palm:
        return float("inf")
    anchors = (0, 5, 9, 13, 17)
    centre = tuple(sum(hand[i][axis] for i in anchors) / len(anchors) for axis in (0, 1))
    return max(dist(hand[tip][:2], centre) for _, _, _, tip in FINGERS.values()) / palm


def is_fist(hand):
    return (
        palm_size(hand) >= CONFIG["fist_palm_width"]
        and fist_tip_ratio(hand) <= CONFIG["fist_tip_radius"]
        and all(finger_shape(hand, finger) != "extended" for finger in FINGERS)
    )


def is_index_only(hand, *, allow_partial=False):
    allowed = ("curled", "other") if allow_partial else ("curled",)
    return finger_shape(hand, "index") == "extended" and all(
        finger_shape(hand, finger) in allowed for finger in ("middle", "ring", "pinky")
    )


def is_shaka(hand):
    if finger_shape(hand, "pinky") != "extended" or any(
        finger_shape(hand, finger) != "curled" for finger in ("index", "middle", "ring")
    ):
        return False

    palm = palm_size(hand)
    first, second, third = (vector(hand[i], hand[i + 1]) for i in (1, 2, 3))
    return (
        palm > 0
        and dist(hand[4], hand[5]) >= CONFIG["thumb_reach"] * palm
        and min(cosine(first, second), cosine(second, third)) >= CONFIG["straight_cosine"]
    )


def index_direction(hand):
    return vector(hand[6][:2], hand[8][:2])


def is_pointing(hand):
    if any(finger_shape(hand, finger) == "extended" for finger in ("middle", "ring", "pinky")):
        return False
    if cosine(vector(hand[6], hand[8]), (0, -1, 0)) >= CONFIG["axis_cosine"]:
        return False

    index_depth = hand[8][2]
    next_tip_depth = min(hand[tip][2] for tip in (12, 16, 20))
    return (
        finger_shape(hand, "index") == "extended"
        or next_tip_depth - index_depth > CONFIG["point_tip_depth"] * palm_size(hand)
    )


def is_finger_guns(hands):
    if len(hands) != 2 or not all(is_index_only(hand) for hand in hands):
        return False

    left, right = sorted(hands, key=lambda hand: hand[6][0])
    axis = CONFIG["axis_cosine"]
    palm = (palm_size(left) + palm_size(right)) / 2
    return (
        cosine(index_direction(left), (1, 0)) >= axis
        and cosine(index_direction(right), (-1, 0)) >= axis
        and dist(left[8][:2], right[8][:2]) <= palm * CONFIG["gun_tip_gap"]
    )


def up_index_offsets(hand, face):
    """Measure signed index offsets from the lips in face widths."""
    if not face:
        return None
    face_width = dist(face[234][:2], face[454][:2])
    if not face_width:
        return None
    lip_x = (face[13][0] + face[14][0]) / 2
    lip_y = (face[13][1] + face[14][1]) / 2
    # Use the whole index segment so the tip may reach the nose while the finger covers the lips.
    tip = hand[8]
    top, bottom = sorted((hand[6], tip), key=lambda point: point[1])
    lip_level = min(max(lip_y, top[1]), bottom[1])
    if bottom[1] > top[1]:
        fraction = (lip_level - top[1]) / (bottom[1] - top[1])
        finger_x = top[0] + (bottom[0] - top[0]) * fraction
    else:
        left, right = sorted((top[0], bottom[0]))
        finger_x = min(max(lip_x, left), right)
    return {
        "shush_x": (finger_x - lip_x) / face_width,
        "shush_y": (lip_level - lip_y) / face_width,
        "um_actually_x": (tip[0] - lip_x) / face_width,
        "um_actually_y": (tip[1] - lip_y) / face_width,
    }


def up_index_reaction(hand, face, *, pointing_up=False):
    if not pointing_up and (
        not is_index_only(hand, allow_partial=True)
        or cosine(index_direction(hand), (0, -1)) < CONFIG["index_up_cosine"]
    ):
        return None

    offsets = up_index_offsets(hand, face)
    if offsets is None:
        return None
    if abs(offsets["shush_x"]) <= CONFIG["shush_x"] and abs(offsets["shush_y"]) <= CONFIG["shush_y"]:
        return "shush"

    dx = abs(offsets["um_actually_x"])
    dy = abs(offsets["um_actually_y"])
    if CONFIG["aside_min_x"] <= dx <= CONFIG["aside_max_x"] and dy <= CONFIG["aside_max_y"]:
        return "um_actually"
    return None


@dataclass(frozen=True)
class FaceMetrics:
    look: float = 0.0
    yaw: float = 0.0
    jaw: float = 0.0
    wide: float = 0.0
    iris_gaze: float | None = None
    smile: float = 0.0
    blink: float = 0.0


def iris_gaze(face):
    if len(face) < 478:
        return None

    offsets = []
    for iris, corner_a, corner_b in ((468, 33, 133), (473, 362, 263)):
        left, right = sorted((face[corner_a][:2], face[corner_b][:2]))
        axis = vector(left, right)
        width_squared = sum(component**2 for component in axis)
        if not width_squared:
            return None
        offset = vector(left, face[iris][:2])
        offsets.append(sum(a * b for a, b in zip(offset, axis)) / width_squared - 0.5)
    return sum(offsets) / len(offsets)


def iris_gaze_delta(metrics, baseline):
    if metrics.iris_gaze is None or baseline.iris_gaze is None:
        return None
    return metrics.iris_gaze - baseline.iris_gaze


def face_metrics(face, blendshapes):
    left, right = sorted((face[33], face[263]), key=lambda point: point[0])
    yaw = 0.0
    if right[0] > left[0]:
        yaw = (face[1][0] - (left[0] + right[0]) / 2) / (right[0] - left[0])
    score = blendshapes.get
    # Subject-left is image-right for the frame MediaPipe sees, including a mirrored input.
    look = (
        score("eyeLookOutLeft", 0) + score("eyeLookInRight", 0)
        - score("eyeLookInLeft", 0) - score("eyeLookOutRight", 0)
    ) / 2
    wide = (score("eyeWideLeft", 0) + score("eyeWideRight", 0)) / 2
    smile = (score("mouthSmileLeft", 0) + score("mouthSmileRight", 0)) / 2
    blink = (score("eyeBlinkLeft", 0) + score("eyeBlinkRight", 0)) / 2
    return FaceMetrics(look, yaw, score("jawOpen", 0), wide, iris_gaze(face), smile, blink)


def smooth_face_metrics(previous, current):
    if previous is None or current is None:
        return current

    alpha = CONFIG["face_ema_alpha"]
    smoothed = {}
    for field in fields(FaceMetrics):
        prior = getattr(previous, field.name)
        sample = getattr(current, field.name)
        smoothed[field.name] = (
            sample if sample is None or prior is None else prior + alpha * (sample - prior)
        )
    return FaceMetrics(**smoothed)


def neutral_baseline(samples):
    if not samples:
        return FaceMetrics()
    iris_samples = [sample.iris_gaze for sample in samples if sample.iris_gaze is not None]
    return FaceMetrics(
        *(median(getattr(sample, field) for sample in samples) for field in ("look", "yaw", "jaw", "wide")),
        iris_gaze=median(iris_samples) if iris_samples else None,
        smile=median(sample.smile for sample in samples),
        blink=median(sample.blink for sample in samples),
    )


def face_deltas(metrics, baseline):
    if metrics is None or baseline is None:
        return None
    return FaceMetrics(
        look=metrics.look - baseline.look,
        yaw=metrics.yaw - baseline.yaw,
        jaw=metrics.jaw - baseline.jaw,
        wide=metrics.wide - baseline.wide,
        iris_gaze=iris_gaze_delta(metrics, baseline),
        smile=metrics.smile - baseline.smile,
        blink=metrics.blink - baseline.blink,
    )


def side_eye_checks(deltas, current, *, blink):
    ratio = CONFIG["face_release_ratio"] if current == "side_eye" else 1.0
    return {
        "iris_pass": deltas is not None and deltas.iris_gaze is not None
        and abs(deltas.iris_gaze) >= CONFIG["iris_delta"] * ratio,
        "look_pass": deltas is not None and abs(deltas.look) >= CONFIG["look_delta"] * ratio,
        # Head turn is allowed: a real side-eye usually turns the head against the gaze.
        "direction_pass": deltas is not None and deltas.iris_gaze is not None
        and deltas.iris_gaze * deltas.look > 0,
        "blink_pass": blink is not None and blink < CONFIG["blink_threshold"],
    }


def classify(hands, face, metrics, baseline, current="neutral", *, raw_blink=0.0):
    matches = set()
    if face:
        for hand in hands:
            matches.add(up_index_reaction(hand.landmarks, face, pointing_up=hand.recognized("Pointing_Up")))
    if is_finger_guns([hand.landmarks for hand in hands]):
        matches.add("finger_guns")
    if any(is_shaka(hand.landmarks) for hand in hands):
        matches.add("shaka")
    if any(
        (hand.recognized("Closed_Fist") and palm_size(hand.landmarks) >= CONFIG["gesture_fist_palm_width"])
        or is_fist(hand.landmarks)
        for hand in hands
    ):
        matches.add("fist")
    if metrics is not None:
        shock_ratio = CONFIG["face_release_ratio"] if current == "shock" else 1.0
        deltas = face_deltas(metrics, baseline)
        # Check the raw blink too so the moving average cannot hide a brief eye closure.
        if all(side_eye_checks(deltas, current, blink=max(metrics.blink, raw_blink)).values()):
            matches.add("side_eye")
        if (
            deltas.jaw >= CONFIG["laugh_jaw"]
            and deltas.smile >= CONFIG["laugh_smile"]
            and any(is_pointing(hand.landmarks) for hand in hands)
        ):
            matches.add("point_laugh")
        if (
            deltas.jaw >= CONFIG["shock_jaw"] * shock_ratio
            or deltas.wide >= CONFIG["shock_wide"] * shock_ratio
        ):
            matches.add("shock")
    return next((reaction for reaction in PRIORITY if reaction in matches), "neutral")


class Debouncer:
    def __init__(self, frames=CONFIG["confirm_frames"], hold=CONFIG["hold_seconds"],
                 release_frames=CONFIG["release_frames"]):
        self.frames = frames
        self.release_frames = release_frames
        self.hold = hold
        self.current = "neutral"
        self.candidate = "neutral"
        self.count = 0
        self.changed_at = float("-inf")

    def update(self, reaction, now):
        if reaction == self.current:
            self.candidate = reaction
            self.count = 0
        elif reaction == self.candidate:
            self.count += 1
        else:
            self.candidate = reaction
            self.count = 1

        required = self.release_frames if self.candidate == "neutral" else self.frames
        if self.count >= required and now - self.changed_at >= self.hold:
            self.current = self.candidate
            self.changed_at = now
            self.count = 0
        return self.current
