"""Load one image per reaction change and compose the shared output frame."""

import json
import random
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

OUTPUT_SIZE = (1280, 720)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
PALETTES = {
    "neutral": ((46, 85, 60), (162, 224, 243)),
    "fist": ((58, 52, 127), (163, 207, 255)),
    "finger_guns": ((108, 59, 44), (197, 223, 246)),
    "um_actually": ((103, 60, 91), (178, 218, 249)),
    "shush": ((82, 78, 45), (195, 230, 240)),
    "side_eye": ((91, 63, 54), (175, 212, 246)),
    "shock": ((64, 49, 121), (170, 218, 255)),
    "point_laugh": ((56, 74, 116), (160, 225, 255)),
    "shaka": ((86, 106, 39), (217, 243, 198)),
}
INK = (45, 41, 40)
WHITE = (247, 247, 255)


def image_paths(directory, reaction):
    if not directory.is_dir():
        return []
    files = [
        path for path in directory.iterdir()
        if path.stem == reaction and path.suffix.lower() in EXTENSIONS and path.is_file()
    ]
    folder = directory / reaction
    if folder.is_dir():
        files.extend(
            path for path in folder.iterdir()
            if path.suffix.lower() in EXTENSIONS and path.is_file()
        )
    random.shuffle(files)
    return files


def fit(image, size):
    width, height = size
    src_height, src_width = image.shape[:2]
    scale = min(width / src_width, height / src_height)
    fit_width = max(1, round(src_width * scale))
    fit_height = max(1, round(src_height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    foreground = cv2.resize(image, (fit_width, fit_height), interpolation=interpolation)
    x, y = (width - fit_width) // 2, (height - fit_height) // 2
    if (fit_width, fit_height) == size:
        return foreground, (x, y, fit_width, fit_height)

    # Crop at source resolution so the blurred background stays cheap for panoramic images.
    crop_width = min(src_width, max(1, round(src_height * width / height)))
    crop_height = min(src_height, max(1, round(src_width * height / width)))
    crop_x, crop_y = (src_width - crop_width) // 2, (src_height - crop_height) // 2
    crop = image[crop_y:crop_y + crop_height, crop_x:crop_x + crop_width]
    small = cv2.resize(crop, (max(1, width // 12), max(1, height // 12)))
    small = cv2.GaussianBlur(small, (0, 0), 3)
    frame = (cv2.resize(small, size) * 0.70).astype(np.uint8)
    frame[y:y + fit_height, x:x + fit_width] = foreground
    return frame, (x, y, fit_width, fit_height)


def polygon(frame, points, color):
    cv2.fillPoly(frame, [np.array(points, dtype=np.int32)], color, lineType=cv2.LINE_AA)


def placeholder(reaction):
    background, fur = PALETTES[reaction]
    frame = np.full((720, 1280, 3), background, dtype=np.uint8)
    for x, y, radius in ((171, 150, 4), (280, 420, 5), (443, 92, 3), (850, 118, 4),
                         (960, 440, 4), (1045, 240, 6), (1130, 530, 3), (143, 560, 3)):
        cv2.circle(frame, (x, y), radius, (212, 222, 222), -1, cv2.LINE_AA)

    for points in (((511, 335), (508, 189), (622, 268)), ((658, 268), (772, 189), (769, 335))):
        polygon(frame, points, fur)
    for points in (((530, 310), (529, 224), (592, 272)), ((688, 272), (751, 224), (750, 310))):
        polygon(frame, points, (151, 148, 223))

    cv2.ellipse(frame, (640, 367), (155, 123), 0, 0, 360, fur, -1, cv2.LINE_AA)
    for x in (585, 695):
        cv2.ellipse(frame, (x, 353), (23, 28 if reaction == "shock" else 17),
                    0, 0, 360, WHITE, -1, cv2.LINE_AA)
        pupil_x = x + (11 if reaction == "side_eye" else 0)
        cv2.ellipse(frame, (pupil_x, 354), (9, 13), 0, 0, 360, INK, -1, cv2.LINE_AA)
    polygon(frame, ((625, 386), (655, 386), (640, 401)), (125, 130, 209))
    if reaction == "shock":
        cv2.ellipse(frame, (640, 433), (23, 23), 0, 0, 360, INK, -1, cv2.LINE_AA)
    else:
        for x in (625, 655):
            cv2.ellipse(frame, (x, 405), (15, 11), 0, 0, 180, INK, 3, cv2.LINE_AA)
    for side in (-1, 1):
        for y, rise in ((396, -12), (417, 0), (438, 12)):
            cv2.line(frame, (640 + side * 105, y), (640 + side * 174, y + rise), INK, 3, cv2.LINE_AA)

    label = reaction.replace("_", " ").upper()
    font = cv2.FONT_HERSHEY_DUPLEX
    (label_width, _), _ = cv2.getTextSize(label, font, 1.7, 3)
    cv2.putText(frame, label, ((1280 - label_width) // 2, 609), font, 1.7, WHITE, 3, cv2.LINE_AA)
    return frame


def santa_hat(frame, center_x, band_y, hat_width):
    """Draw a hat whose fur band is centred on (center_x, band_y) and is hat_width pixels wide."""
    unit = hat_width / 210

    def point(x, offset_y):
        return round(center_x + x * unit), round(band_y + offset_y * unit)

    red = (59, 50, 214)
    polygon(frame, [point(-102, 0), point(-70, -55), point(-6, -117),
                    point(59, -95), point(109, -61), point(84, 2)], red)
    polygon(frame, [point(-6, -117), point(59, -95), point(109, -61),
                    point(67, -62), point(52, -84)], (57, 43, 171))
    cv2.line(frame, point(-89, 2), point(81, 2), WHITE, max(1, round(29 * unit)), cv2.LINE_AA)
    cv2.circle(frame, point(107, -58), max(1, round(18 * unit)), WHITE, -1, cv2.LINE_AA)


FESTIVE_NAME = re.compile(r"santa|christmas|xmas", re.IGNORECASE)
_cat_faces = None


def detect_hat(image):
    """Place a hat from OpenCV's cat-face detector; return (cx, band_y, width) fractions or None."""
    global _cat_faces
    if _cat_faces is None:
        _cat_faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml")
    height, width = image.shape[:2]
    gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    side = min(width, height)
    faces = _cat_faces.detectMultiScale(gray, 1.05, 3, minSize=(side // 4, side // 4))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    return (x + w / 2) / width, (y + 0.08 * h) / height, 1.05 * w / width


def hat_placement(path, image, overrides):
    """Return the hat as (cx, band_y, width) fractions of the image, or None for no hat."""
    key = path.parent.name + "/" + path.name
    if key in overrides:
        return overrides[key]
    if FESTIVE_NAME.search(path.stem):
        return None
    return detect_hat(image) or (0.5, 0.2, 0.3)


def load_overrides(directory):
    try:
        data = json.loads((directory / "hats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {key: value for key, value in data.items() if not key.startswith("_")}


class Memes:
    def __init__(self, directory, size=OUTPUT_SIZE):
        self.directory = directory
        self.size = size
        self.overrides = load_overrides(directory)
        self.reaction = None
        self.base = None
        self.with_hat = None

    def frame(self, reaction, hat=True):
        if reaction != self.reaction:
            loaded = self.load(reaction)
            if loaded is None:
                self.base, _ = fit(placeholder(reaction), self.size)
                self.with_hat = self.base.copy()
                santa_hat(self.with_hat, 640, round(0.335 * 720), 210)
            else:
                self.base, hat_pixels = loaded
                self.with_hat = self.base.copy()
                if hat_pixels is not None:
                    santa_hat(self.with_hat, *hat_pixels)
            self.reaction = reaction
        return self.with_hat if hat else self.base

    def load(self, reaction):
        for path in image_paths(self.directory, reaction):
            try:
                with Image.open(path) as image:
                    rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
            except (OSError, Image.DecompressionBombError):
                continue
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            frame, (x, y, width, height) = fit(image, self.size)
            placement = hat_placement(path, image, self.overrides)
            hat_pixels = None
            if placement is not None:
                cx, band_y, hat_width = placement
                hat_pixels = (x + cx * width, y + band_y * height, hat_width * width)
            return frame, hat_pixels
        return None
