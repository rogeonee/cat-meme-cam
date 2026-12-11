import pytest

from catcam.detect import (
    FINGERS,
    Debouncer,
    FaceMetrics,
    Hand,
    classify,
    face_metrics,
    finger_shape,
    is_finger_guns,
    is_fist,
    is_index_only,
    is_shaka,
    neutral_baseline,
    smooth_face_metrics,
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
    assert is_fist(hand_with(scale=0.7))
    assert not is_fist(hand_with(scale=0.6))
    assert not is_fist(hand_with("index", scale=2))


def test_closed_fist_label_accepts_smaller_palm_with_confident_score():
    hand = hand_with(scale=0.6)  # Palm width .054, between the label and geometry thresholds.
    assert classify([Hand(hand, "Closed_Fist", 0.50)], [], None, FaceMetrics()) == "fist"
    assert classify([Hand(hand, "Closed_Fist", 0.49)], [], None, FaceMetrics()) == "neutral"
    assert classify([Hand(hand_with(scale=0.5), "Closed_Fist", 0.90)], [], None, FaceMetrics()) == "neutral"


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


@pytest.mark.parametrize(("extended", "gesture", "expected"), [
    (("pinky",), "None", True),
    (("index", "pinky"), "ILoveYou", False),
    ((), "Closed_Fist", False),
    (("index", "middle", "ring", "pinky"), "Open_Palm", False),
])
def test_shaka_requires_extended_thumb_and_pinky_and_three_folded_fingers(extended, gesture, expected):
    hand = hand_with(*extended)
    hand[1:5] = [(-0.028, -0.025, 0), (-0.058, -0.030, 0),
                 (-0.085, -0.033, 0), (-0.112, -0.035, 0)]
    assert is_shaka(hand) is expected
    assert (classify([Hand(hand, gesture, 0.90)], [], None, FaceMetrics()) == "shaka") is expected


def test_shaka_rejects_a_tucked_or_bent_thumb():
    hand = hand_with("pinky")
    hand[1:5] = [(-0.028, -0.025, 0), (-0.036, -0.034, 0),
                 (-0.044, -0.043, 0), (-0.052, -0.052, 0)]
    assert not is_shaka(hand)
    hand[4] = (-0.115, -0.030, 0)
    assert not is_shaka(hand)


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


def face_for_index():
    face = [(0.5, 0.45, 0)] * 468
    face[234], face[454] = (0.36, 0.40, 0), (0.64, 0.40, 0)
    return face


def test_shush_is_over_lips_and_um_actually_is_beside_face():
    face = face_for_index()
    shush = [(x + 0.545, y + 0.60, z) for x, y, z in hand_with("index")]
    aside = [(x + 0.73, y + 0.60, z) for x, y, z in hand_with("index")]
    assert up_index_reaction(shush, face) == "shush"
    assert up_index_reaction(aside, face) == "um_actually"
    laugh = FaceMetrics(jaw=0.90, smile=0.50)
    assert classify([Hand(shush)], face, laugh, FaceMetrics()) == "shush"
    assert classify([Hand(aside)], face, laugh, FaceMetrics()) == "um_actually"


def test_pointing_up_label_recovers_raised_index_geometry_and_respects_location():
    face = face_for_index()
    # The landmarks make the middle finger look extended, and the tip is in the expanded box.
    aside = [(x + 0.87, y + 0.86, z) for x, y, z in hand_with("index", "middle")]
    shush = [(x - 0.325, y - 0.26, z) for x, y, z in aside]
    outside = [(x + 0.10, y, z) for x, y, z in aside]
    assert classify([Hand(aside, "Pointing_Up", 0.50)], face, None, FaceMetrics()) == "um_actually"
    assert classify([Hand(aside, "Pointing_Up", 0.49)], face, None, FaceMetrics()) == "neutral"
    assert classify([Hand(shush, "Pointing_Up", 0.50)], face, None, FaceMetrics()) == "shush"
    assert classify([Hand(outside, "Pointing_Up", 0.90)], face, None, FaceMetrics()) == "neutral"


def test_pointing_up_geometry_accepts_diagonal_index_and_partly_folded_finger():
    hand = hand_with("index")
    hand[11] = (-0.015, -0.121, 0)
    hand[12] = (-0.015, -0.121, -0.003)
    assert finger_shape(hand, "middle") == "other"
    diagonal = [(0.75 * x + 0.66 * y + 0.85, -0.66 * x + 0.75 * y + 0.60, z) for x, y, z in hand]
    assert up_index_reaction(diagonal, face_for_index()) == "um_actually"


@pytest.mark.parametrize("sign", [-1, 1])
def test_side_eye_needs_strong_agreeing_signals_and_allows_head_turn(sign):
    # Values from a live session: side-eye look ~0.9 / iris ~0.15, ordinary glances look <= 0.47 / iris <= 0.09.
    baseline = FaceMetrics(iris_gaze=0.0)
    for metrics in (
        FaceMetrics(look=sign * 0.90),
        FaceMetrics(look=sign * 0.90, iris_gaze=sign * 0.05),
        FaceMetrics(look=sign * 0.45, iris_gaze=sign * 0.15),
        FaceMetrics(look=sign * 0.90, iris_gaze=-sign * 0.15),
    ):
        assert classify([], [], metrics, baseline) == "neutral"
    turned = FaceMetrics(look=sign * 0.90, iris_gaze=sign * 0.15, yaw=-sign * 0.50)
    assert classify([], [], turned, baseline) == "side_eye"


def face_with_gaze(offset, yaw=0):
    face = [(0.5, 0.45, 0)] * 478
    for iris, left, right, x, width in ((468, 33, 133, 0.30, 0.12), (473, 362, 263, 0.61, 0.08)):
        face[left], face[right] = (x, 0.40, 0), (x + width, 0.40, 0)
        face[iris] = (x + width * (0.5 + offset), 0.40, 0)
    face[1] = (0.495 + yaw * 0.39, 0.46, 0)
    return face


def gaze_scores(direction, score):
    if direction > 0:
        return {"eyeLookOutLeft": score, "eyeLookInRight": score}
    return {"eyeLookOutRight": score, "eyeLookInLeft": score}


@pytest.mark.parametrize("direction", [-1, 1])
def test_side_eye_uses_calibrated_eye_width_and_hysteresis(direction):
    baseline = neutral_baseline([face_metrics(face_with_gaze(offset), {}) for offset in (0.01, 0.03, 0.04)])
    assert baseline.iris_gaze == pytest.approx(0.03)
    hard = face_metrics(face_with_gaze(0.03 + direction * 0.15, yaw=-direction * 0.40), gaze_scores(direction, 0.90))
    assert classify([], [], hard, baseline) == "side_eye"
    easing = face_metrics(face_with_gaze(0.03 + direction * 0.09), gaze_scores(direction, 0.55))
    assert classify([], [], easing, baseline) == "neutral"
    assert classify([], [], easing, baseline, current="side_eye") == "side_eye"
    assert classify([], [], baseline, baseline, current="side_eye") == "neutral"


def test_missing_iris_landmarks_or_baseline_prevent_side_eye():
    face = face_with_gaze(0.20)[:468]
    metrics = face_metrics(face, {"eyeLookInLeft": 0.5})
    assert metrics.iris_gaze is None
    assert classify([], [], metrics, FaceMetrics(iris_gaze=0.25)) == "neutral"
    assert classify([], [], FaceMetrics(look=0.3, iris_gaze=0.25), FaceMetrics()) == "neutral"


def test_side_eye_is_suppressed_during_blinks():
    face = face_with_gaze(0.22)
    scores = {**gaze_scores(1, 0.9), "eyeBlinkLeft": 0.6, "eyeBlinkRight": 0.4}
    blinking = face_metrics(face, scores)
    open_eyes = face_metrics(face, gaze_scores(1, 0.9))
    baseline = FaceMetrics(iris_gaze=0.0)
    assert blinking.blink == pytest.approx(0.50)
    assert classify([], [], open_eyes, baseline) == "side_eye"
    assert classify([], [], blinking, baseline, current="side_eye") == "neutral"
    one_frame_blink = smooth_face_metrics(open_eyes, blinking)
    assert one_frame_blink.blink == pytest.approx(0.175)
    assert classify([], [], one_frame_blink, baseline, raw_blink=blinking.blink) == "neutral"


def test_face_smoothing_weights_new_samples_and_drops_missing_iris():
    initial = FaceMetrics(look=0.20, iris_gaze=0.10, jaw=0.30)
    next_frame = FaceMetrics(look=0.60, iris_gaze=0.30, jaw=0.50)
    smoothed = smooth_face_metrics(initial, next_frame)
    assert smoothed.look == pytest.approx(0.34)
    assert smoothed.iris_gaze == pytest.approx(0.17)
    assert smoothed.jaw == pytest.approx(0.37)
    missing_iris = smooth_face_metrics(smoothed, FaceMetrics())
    assert missing_iris.iris_gaze is None
    assert smooth_face_metrics(missing_iris, next_frame).iris_gaze == next_frame.iris_gaze
    assert smooth_face_metrics(smoothed, None) is None
    assert smooth_face_metrics(None, next_frame) == next_frame


def test_point_laugh_requires_a_point_and_open_smile():
    hand = horizontal_index(0.35, 1)
    face = face_with_gaze(0)
    baseline = neutral_baseline([face_metrics(face, {"mouthSmileLeft": 0.20, "mouthSmileRight": 0.10})])
    laugh = face_metrics(face, {"jawOpen": 0.60, "mouthSmileLeft": 0.45, "mouthSmileRight": 0.55})
    assert baseline.smile == pytest.approx(0.15)
    assert laugh.smile == pytest.approx(0.50)
    assert classify([Hand(hand)], face, laugh, baseline) == "point_laugh"
    assert classify([Hand(hand)], face, FaceMetrics(jaw=0.60, smile=0.30), baseline) == "shock"
    assert classify([Hand(hand)], face, FaceMetrics(jaw=0.15, smile=0.50), baseline) == "neutral"
    assert classify([], face, laugh, baseline) == "shock"
    assert classify([Hand(hand_with("index", "middle"))], face, laugh, baseline) == "shock"
    assert classify([Hand(hand_with("index"))], face, laugh, baseline) == "shock"


def test_point_laugh_accepts_foreshortened_index_closer_in_depth():
    hand = front_fist()
    x, y, _ = hand[5]
    hand[6] = (x, y + 0.003, -0.040)
    hand[7] = (x, y + 0.010, -0.034)
    hand[8] = (x, y + 0.021, -0.068)
    laugh = FaceMetrics(jaw=0.60, smile=0.50)
    assert finger_shape(hand, "index") != "extended"
    assert is_fist(hand)
    assert classify([Hand(hand)], [], laugh, FaceMetrics()) == "point_laugh"
    assert classify([Hand(front_fist())], [], laugh, FaceMetrics()) == "fist"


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


def test_debouncer_requires_twelve_consecutive_frames_to_release():
    debounce = Debouncer(frames=1, hold=0)
    assert debounce.update("um_actually", 0) == "um_actually"
    for frame in range(1, 12):
        assert debounce.update("neutral", frame / 30) == "um_actually"
    assert debounce.update("um_actually", 12 / 30) == "um_actually"
    for frame in range(13, 24):
        assert debounce.update("neutral", frame / 30) == "um_actually"
    assert debounce.update("neutral", 24 / 30) == "neutral"
