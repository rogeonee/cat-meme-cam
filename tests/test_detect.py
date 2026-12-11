import pytest

from catcam.detect import (
    FINGERS,
    Debouncer,
    FaceMetrics,
    classify,
    finger_shape,
    is_finger_guns,
    is_fist,
    is_index_only,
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
    assert is_fist(hand_with(scale=2))
    assert not is_fist(hand_with())
    assert not is_fist(hand_with("index", scale=2))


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
    assert classify([shush], face, FaceMetrics(jaw=0.90), FaceMetrics()) == "shush"


@pytest.mark.parametrize("look", [-0.43, 0.43])
def test_gaze_requires_a_forward_head(look):
    assert classify([], [], FaceMetrics(look=look), FaceMetrics()) == "side_eye"
    assert classify([], [], FaceMetrics(look=look, yaw=0.30), FaceMetrics()) == "neutral"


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
