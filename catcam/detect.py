"""Geometry and reaction selection, independent of MediaPipe and OpenCV."""

from dataclasses import dataclass
from math import dist
from statistics import median

CONFIG = {
    "calibration_seconds": 1.0,
    "calibration_min_samples": 5,
    "confirm_frames": 5,
    "hold_seconds": 0.30,
    "straight_cosine": 0.76,
    "curled_cosine": 0.55,
    "extended_reach": 1.10,
    "curled_reach": 1.05,
    "fist_palm_width": 0.15,   # Fraction of the camera image width
    "fist_thumb_reach": 0.90,  # In palm lengths
    "axis_cosine": 0.80,
    "gun_tip_gap": 0.75,       # In mean palm lengths
    "shush_x": 0.23,           # In face widths
    "shush_y": 0.19,
    "aside_min_x": 0.35,
    "aside_max_x": 1.05,
    "aside_max_y": 0.75,
    "look_delta": 0.29,
    "look_max_yaw_delta": 0.14,
    "look_max_yaw": 0.22,
    "shock_jaw": 0.44,
    "shock_wide": 0.38,
    "face_release_ratio": 0.82,
}

REACTIONS = ("neutral", "fist", "finger_guns", "um_actually", "shush", "side_eye", "shock")
PRIORITY = ("shush", "finger_guns", "fist", "um_actually", "shock", "side_eye")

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


def is_fist(hand):
    palm = palm_size(hand)
    return (
        palm >= CONFIG["fist_palm_width"]
        and dist(hand[4][:2], hand[5][:2]) <= palm * CONFIG["fist_thumb_reach"]
        and all(finger_shape(hand, finger) == "curled" for finger in FINGERS)
    )


def is_index_only(hand):
    return finger_shape(hand, "index") == "extended" and all(
        finger_shape(hand, finger) == "curled" for finger in ("middle", "ring", "pinky")
    )


def index_direction(hand):
    return vector(hand[6][:2], hand[8][:2])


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


def up_index_reaction(hand, face):
    if not is_index_only(hand) or cosine(index_direction(hand), (0, -1)) < CONFIG["axis_cosine"]:
        return None

    face_width = dist(face[234][:2], face[454][:2])
    if not face_width:
        return None
    lip_x = (face[13][0] + face[14][0]) / 2
    lip_y = (face[13][1] + face[14][1]) / 2
    # Use the whole index segment so the tip may reach the nose while the finger covers the lips.
    pip, tip = hand[6], hand[8]
    lip_level = min(max(lip_y, tip[1]), pip[1])
    fraction = (lip_level - tip[1]) / (pip[1] - tip[1])
    finger_x = tip[0] + (pip[0] - tip[0]) * fraction
    if (
        abs(finger_x - lip_x) <= CONFIG["shush_x"] * face_width
        and abs(lip_level - lip_y) <= CONFIG["shush_y"] * face_width
    ):
        return "shush"

    dx = abs(tip[0] - lip_x) / face_width
    dy = abs(tip[1] - lip_y) / face_width
    if CONFIG["aside_min_x"] <= dx <= CONFIG["aside_max_x"] and dy <= CONFIG["aside_max_y"]:
        return "um_actually"
    return None


@dataclass(frozen=True)
class FaceMetrics:
    look: float = 0.0
    yaw: float = 0.0
    jaw: float = 0.0
    wide: float = 0.0


def face_metrics(face, blendshapes):
    left, right = sorted((face[33], face[263]), key=lambda point: point[0])
    yaw = 0.0
    if right[0] > left[0]:
        yaw = (face[1][0] - (left[0] + right[0]) / 2) / (right[0] - left[0])
    score = blendshapes.get
    look = (
        score("eyeLookOutLeft", 0) + score("eyeLookInRight", 0)
        - score("eyeLookInLeft", 0) - score("eyeLookOutRight", 0)
    ) / 2
    wide = (score("eyeWideLeft", 0) + score("eyeWideRight", 0)) / 2
    return FaceMetrics(look, yaw, score("jawOpen", 0), wide)


def neutral_baseline(samples):
    if not samples:
        return FaceMetrics()
    return FaceMetrics(*(median(getattr(sample, field) for sample in samples)
                         for field in ("look", "yaw", "jaw", "wide")))


def classify(hands, face, metrics, baseline, current="neutral"):
    matches = set()
    if face:
        for hand in hands:
            matches.add(up_index_reaction(hand, face))
    if is_finger_guns(hands):
        matches.add("finger_guns")
    if any(is_fist(hand) for hand in hands):
        matches.add("fist")
    if metrics is not None:
        look_ratio = CONFIG["face_release_ratio"] if current == "side_eye" else 1.0
        shock_ratio = CONFIG["face_release_ratio"] if current == "shock" else 1.0
        if (
            abs(metrics.look - baseline.look) >= CONFIG["look_delta"] * look_ratio
            and abs(metrics.yaw - baseline.yaw) <= CONFIG["look_max_yaw_delta"]
            and abs(metrics.yaw) <= CONFIG["look_max_yaw"]
        ):
            matches.add("side_eye")
        if (
            metrics.jaw - baseline.jaw >= CONFIG["shock_jaw"] * shock_ratio
            or metrics.wide - baseline.wide >= CONFIG["shock_wide"] * shock_ratio
        ):
            matches.add("shock")
    return next((reaction for reaction in PRIORITY if reaction in matches), "neutral")


class Debouncer:
    def __init__(self, frames=CONFIG["confirm_frames"], hold=CONFIG["hold_seconds"]):
        self.frames = frames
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

        if self.count >= self.frames and now - self.changed_at >= self.hold:
            self.current = self.candidate
            self.changed_at = now
            self.count = 0
        return self.current
