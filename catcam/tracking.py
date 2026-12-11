"""Download the official models and adapt MediaPipe results for classification."""

import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from catcam.detect import Hand

MODEL_ROOT = "https://storage.googleapis.com/mediapipe-models/"
MODEL_PATHS = {
    "gesture_recognizer": "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
    "face_landmarker": "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
HAND_MIN_CONFIDENCE = 0.30  # Detection and presence scores, and tracking IoU


def model_file(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{name}.task"
    if destination.is_file() and destination.stat().st_size:
        return str(destination)

    print(f"Downloading {destination.name} from MediaPipe…", file=sys.stderr)
    with NamedTemporaryFile(dir=directory, suffix=".download", delete=False) as temporary:
        path = Path(temporary.name)
        try:
            with urlopen(MODEL_ROOT + MODEL_PATHS[name], timeout=30) as response:
                shutil.copyfileobj(response, temporary)
            temporary.close()
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)
    return str(destination)


class Tracking:
    def __init__(self, directory, resources: ExitStack):
        mode = vision.RunningMode.VIDEO
        self.hands = resources.enter_context(vision.GestureRecognizer.create_from_options(
            vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_buffer=Path(model_file(directory, "gesture_recognizer")).read_bytes()),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=HAND_MIN_CONFIDENCE,
                min_hand_presence_confidence=HAND_MIN_CONFIDENCE,
                min_tracking_confidence=HAND_MIN_CONFIDENCE,
            )
        ))
        self.face = resources.enter_context(vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=Path(model_file(directory, "face_landmarker")).read_bytes()),
                running_mode=mode,
                num_faces=1,
                output_face_blendshapes=True,
            )
        ))

    def detect(self, frame, timestamp_ms):
        height, width = frame.shape[:2]
        aspect = height / width
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hand_result = self.hands.recognize_for_video(image, timestamp_ms)
        face = self.face.detect_for_video(image, timestamp_ms)

        def points(landmarks):
            # MediaPipe's z is in x units. Put y in the same units for Euclidean geometry.
            return [(point.x, point.y * aspect, point.z) for point in landmarks]

        blendshapes = {
            category.category_name: category.score
            for category in (face.face_blendshapes[0] if face.face_blendshapes else ())
        }
        face_points = points(face.face_landmarks[0]) if face.face_landmarks else []
        hands = []
        for index, landmarks in enumerate(hand_result.hand_landmarks):
            categories = hand_result.gestures[index] if index < len(hand_result.gestures) else []
            top = max(categories, key=lambda category: category.score, default=None)
            if top is None:
                hands.append(Hand(points(landmarks)))
            else:
                hands.append(Hand(points(landmarks), top.category_name, top.score))
        return hands, face_points, blendshapes
