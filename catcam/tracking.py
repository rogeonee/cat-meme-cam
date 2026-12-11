"""Download the official models and adapt MediaPipe results to geometry arrays."""

import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_ROOT = "https://storage.googleapis.com/mediapipe-models/"
MODEL_PATHS = {
    "hand_landmarker": "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker": "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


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
        self.hands = resources.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_file(directory, "hand_landmarker")),
                running_mode=mode,
                num_hands=2,
            )
        ))
        self.face = resources.enter_context(vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_file(directory, "face_landmarker")),
                running_mode=mode,
                num_faces=1,
                output_face_blendshapes=True,
            )
        ))

    def detect(self, frame, timestamp_ms):
        height, width = frame.shape[:2]
        aspect = height / width
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands = self.hands.detect_for_video(image, timestamp_ms).hand_landmarks
        face = self.face.detect_for_video(image, timestamp_ms)

        def points(landmarks):
            # MediaPipe's z is in x units. Put y in the same units for Euclidean geometry.
            return [(point.x, point.y * aspect, point.z) for point in landmarks]

        blendshapes = {
            category.category_name: category.score
            for category in (face.face_blendshapes[0] if face.face_blendshapes else ())
        }
        face_points = points(face.face_landmarks[0]) if face.face_landmarks else []
        return [points(hand) for hand in hands], face_points, blendshapes
