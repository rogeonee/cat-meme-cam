import pytest

from catcam.detect import (
    FINGERS,
    Debouncer,
    FaceMetrics,
    classify,
    face_metrics,
    finger_shape,
    is_finger_guns,
    is_fist,
    is_index_only,
    neutral_baseline,
    up_index_reaction,
)


def hand_with(*extended, scale=1):
    hand = [(0.0, 0.0, 0.0)] * 21
    hand[4] = (-0.046, -0.060, 0)
    for x, (name, (mcp, pip, dip, tip)) in zip((-0.045, -0.015, 0.015, 0.045), FINGERS.items()):
        hand[mcp] = (x, -0.070, 0)
        hand[pip] = (x, -0.110, 0)
        if name in extended:
            hand[dip] = (x, -0.137, 0)
            hand[tip] = (x, -0.158, 0)
        else:
            hand[dip] = (x, -0.108, -0.021)
            hand[tip] = (x, -0.081, -0.028)
    return [tuple(component * scale for component in point) for point in hand]


def test_finger_extended_and_curled():
    hand = hand_with("index")
    assert finger_shape(hand, "index") == "extended"
    assert finger_shape(hand, "middle") == "curled"


def test_fist_must_be_closed_and_close():
    assert is_fist(hand_with(scale=1.2))
    assert not is_fist(hand_with())
    assert not is_fist(hand_with("index", scale=2))


def front_fist():
    hand = hand_with(scale=1.2)
    hand[4] = (-0.16, -0.05, 0)
    for mcp, pip, dip, tip in FINGERS.values():
        x, y, _ = hand[mcp]
        hand[pip] = (x, y + 0.003, -0.002)
        hand[dip] = (x, y + 0.010, -0.004)
        hand[tip] = (x, y + 0.021, -0.006)
    return hand


def test_front_facing_fist_with_foreshortened_fingers():
    hand = front_fist()
    assert all(finger_shape(hand, finger) == "other" for finger in FINGERS)
    assert is_fist(hand)


def test_only_index_is_extended():
    assert is_index_only(hand_with("index"))
    assert not is_index_only(hand_with("index", "middle"))
    assert not is_index_only(hand_with())


def horizontal_index(wrist_x, direction, y=0.4):
    return [(wrist_x - direction * py, y + px, z) for px, py, z in hand_with("index")]


def test_two_hands_must_point_toward_each_other_with_nearby_tips():
    left = horizontal_index(0.22, 1)
    right = horizontal_index(0.57, -1)
    assert is_finger_guns([right, left])
    assert not is_finger_guns([left])
    assert not is_finger_guns([left, horizontal_index(0.57, 1)])
    assert not is_finger_guns([left, horizontal_index(0.76, -1)])
    assert not is_finger_guns([left, horizontal_index(0.57, -1, y=0.55)])


def test_shush_is_over_lips_and_um_actually_is_beside_face():
    face = [(0.5, 0.45, 0)] * 468
    face[234], face[454] = (0.36, 0.40, 0), (0.64, 0.40, 0)
    shush = [(x + 0.545, y + 0.60, z) for x, y, z in hand_with("index")]
    aside = [(x + 0.73, y + 0.60, z) for x, y, z in hand_with("index")]
    assert up_index_reaction(shush, face) == "shush"
    assert up_index_reaction(aside, face) == "um_actually"
    laugh = FaceMetrics(jaw=0.90, smile=0.50)
    assert classify([shush], face, laugh, FaceMetrics()) == "shush"
    assert classify([aside], face, laugh, FaceMetrics()) == "um_actually"


@pytest.mark.parametrize("look", [-0.43, 0.43])
def test_blendshape_gaze_allows_moderate_head_turn(look):
    assert classify([], [], FaceMetrics(look=look), FaceMetrics()) == "side_eye"
    assert classify([], [], FaceMetrics(look=look / 2, yaw=0.23), FaceMetrics()) == "side_eye"
    assert classify([], [], FaceMetrics(look=look, yaw=0.30), FaceMetrics()) == "neutral"


def face_with_gaze(offset, yaw=0):
    face = [(0.5, 0.45, 0)] * 478
    for iris, left, right, x, width in ((468, 33, 133, 0.30, 0.12), (473, 362, 263, 0.61, 0.08)):
        face[left], face[right] = (x, 0.40, 0), (x + width, 0.40, 0)
        face[iris] = (x + width * (0.5 + offset), 0.40, 0)
    face[1] = (0.495 + yaw * 0.39, 0.46, 0)
    return face


@pytest.mark.parametrize("direction", [-1, 1])
def test_iris_gaze_uses_calibrated_eye_width_and_hysteresis(direction):
    baseline = neutral_baseline([face_metrics(face_with_gaze(offset), {}) for offset in (0.01, 0.03, 0.04)])
    assert baseline.iris_gaze == pytest.approx(0.03)
    hard = face_metrics(face_with_gaze(0.03 + direction * 0.16, yaw=-direction * 0.23), {})
    assert classify([], [], hard, baseline) == "side_eye"
    easing = face_metrics(face_with_gaze(0.03 + direction * 0.12), {})
    assert classify([], [], easing, baseline) == "neutral"
    assert classify([], [], easing, baseline, current="side_eye") == "side_eye"
    assert classify([], [], baseline, baseline, current="side_eye") == "neutral"


def test_missing_iris_landmarks_keep_blendshape_fallback():
    face = face_with_gaze(0.20)[:468]
    metrics = face_metrics(face, {"eyeLookInLeft": 0.5})
    assert metrics.iris_gaze is None
    assert classify([], [], metrics, FaceMetrics(iris_gaze=0.25)) == "side_eye"
    assert classify([], [], face_metrics(face, {}), FaceMetrics(iris_gaze=0.25)) == "neutral"


def test_point_laugh_requires_a_point_and_open_smile():
    hand = horizontal_index(0.35, 1)
    face = face_with_gaze(0)
    baseline = neutral_baseline([face_metrics(face, {"mouthSmileLeft": 0.20, "mouthSmileRight": 0.10})])
    laugh = face_metrics(face, {"jawOpen": 0.60, "mouthSmileLeft": 0.45, "mouthSmileRight": 0.55})
    assert baseline.smile == pytest.approx(0.15)
    assert laugh.smile == pytest.approx(0.50)
    assert classify([hand], face, laugh, baseline) == "point_laugh"
    assert classify([hand], face, FaceMetrics(jaw=0.60, smile=0.30), baseline) == "shock"
    assert classify([hand], face, FaceMetrics(jaw=0.15, smile=0.50), baseline) == "neutral"
    assert classify([], face, laugh, baseline) == "shock"
    assert classify([hand_with("index", "middle")], face, laugh, baseline) == "shock"
    assert classify([hand_with("index")], face, laugh, baseline) == "shock"


def test_point_laugh_accepts_foreshortened_index_closer_in_depth():
    hand = front_fist()
    x, y, _ = hand[5]
    hand[6] = (x, y + 0.003, -0.040)
    hand[7] = (x, y + 0.010, -0.034)
    hand[8] = (x, y + 0.021, -0.068)
    laugh = FaceMetrics(jaw=0.60, smile=0.50)
    assert finger_shape(hand, "index") != "extended"
    assert is_fist(hand)
    assert classify([hand], [], laugh, FaceMetrics()) == "point_laugh"
    assert classify([front_fist()], [], laugh, FaceMetrics()) == "fist"


def test_debouncer_requires_consecutive_frames_and_respects_minimum_hold():
    debounce = Debouncer(frames=3, hold=0.30)
    assert debounce.update("shock", 0.00) == "neutral"
    assert debounce.update("shock", 0.02) == "neutral"
    assert debounce.update("neutral", 0.04) == "neutral"
    assert debounce.update("shock", 0.06) == "neutral"
    assert debounce.update("shock", 0.08) == "neutral"
    assert debounce.update("shock", 0.10) == "shock"
    assert debounce.update("fist", 0.12) == "shock"
    assert debounce.update("fist", 0.14) == "shock"
    assert debounce.update("fist", 0.16) == "shock"
    assert debounce.update("fist", 0.41) == "fist"
