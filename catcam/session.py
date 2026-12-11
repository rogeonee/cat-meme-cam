"""Write per-frame detection diagnostics and keyboard events as JSON Lines."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
from math import isfinite

from catcam.detect import (
    cosine,
    face_deltas,
    fist_tip_ratio,
    index_direction,
    is_index_only,
    is_pointing,
    is_shaka,
    palm_size,
    side_eye_checks,
    up_index_offsets,
)


def hand_record(hand, face):
    landmarks = hand.landmarks
    return {
        "gesture": hand.gesture,
        "score": hand.score,
        "palm_size": palm_size(landmarks),
        "fist_tip_ratio": fist_tip_ratio(landmarks),
        "is_index_only": is_index_only(landmarks),
        "is_index_only_allow_partial": is_index_only(landmarks, allow_partial=True),
        "up_index_cosine": cosine(index_direction(landmarks), (0, -1)),
        "up_index_offsets": up_index_offsets(landmarks, face),
        "is_pointing": is_pointing(landmarks),
        "is_shaka": is_shaka(landmarks),
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 3) if isfinite(value) else None
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def frame_record(*, t, frame_index, frame_size, reaction, forced, candidate, debouncer,
                 hands, face, raw, smoothed, baseline, current):
    deltas = face_deltas(smoothed, baseline)
    blink = max(smoothed.blink, raw.blink) if raw is not None and smoothed is not None else None
    width, height = frame_size
    return rounded({
        "t": t,
        "frame": frame_index,
        "frame_size": {"width": width, "height": height},
        "reaction": reaction,
        "forced_reaction": forced,
        "classifier_candidate": candidate,
        "debouncer_candidate": debouncer.candidate,
        "debouncer_count": debouncer.count,
        "calibrated": baseline is not None,
        "hands": [hand_record(hand, face) for hand in hands],
        "face": {
            "raw": asdict(raw) if raw is not None else None,
            "smoothed": asdict(smoothed) if smoothed is not None else None,
            "baseline": asdict(baseline) if baseline is not None else None,
            "deltas": asdict(deltas) if deltas is not None else None,
            "side_eye": side_eye_checks(deltas, current, blink=blink),
        },
    })


class SessionLog:
    def __init__(self, stream):
        self.stream = stream

    def write(self, record, *, flush=False):
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        if flush:
            self.stream.flush()

    def event(self, event, *, t, frame, **details):
        self.write({"event": event, "t": round(t, 3), "frame": frame, **details}, flush=True)


@contextmanager
def session_log(directory):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    while True:
        path = directory / f"session-{stamp:%Y%m%d-%H%M%S}.jsonl"
        try:
            stream = path.open("x", encoding="utf-8")
        except FileExistsError:
            stamp += timedelta(seconds=1)
        else:
            break
    try:
        with stream:
            print(f"Session log: {path}", flush=True)
            yield SessionLog(stream)
    finally:
        print(f"Session log saved: {path}", flush=True)
