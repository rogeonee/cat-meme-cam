"""Capture, track, and display cat reactions."""

import argparse
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2

from catcam.detect import (
    CONFIG,
    HAND_EDGES,
    REACTIONS,
    Debouncer,
    classify,
    face_metrics,
    fist_tip_ratio,
    iris_gaze_delta,
    is_shaka,
    neutral_baseline,
    palm_size,
    smooth_face_metrics,
)
from catcam.memes import OUTPUT_SIZE, Memes
from catcam.session import frame_record, session_log
from catcam.tracking import Tracking

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = sys.platform == "win32"
CAMERA_HINT = (
    "Settings > Privacy & security > Camera, and close other apps using it" if WINDOWS
    else "macOS Camera permission"
)
FPS = 30
DEBUG_HINT = "d debug · c calibrate · l mark · h hat · 1-9 force · 0 auto · q quit"
DEBUG_FONT = cv2.FONT_HERSHEY_SIMPLEX


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def arguments(argv):
    parser = argparse.ArgumentParser(description="Turn webcam reactions into Christmas cat memes.")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--video", type=Path, help="read a video file instead of a webcam")
    parser.add_argument("--vcam", action="store_true", help="send the meme to OBS Virtual Camera")
    parser.add_argument("--no-preview", action="store_true", help="hide the Camera window")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                        help="mirror the camera feed and tracking (default: on)")
    parser.add_argument("--headless", action="store_true", help="hide both windows and print each reaction")
    parser.add_argument("--frames", type=positive_int, help="stop after this many frames")
    parser.add_argument("--no-log", action="store_true", help="disable the session log")
    return parser.parse_args(argv)


def virtual_camera(resources):
    try:
        import pyvirtualcam

        camera = resources.enter_context(pyvirtualcam.Camera(
            width=OUTPUT_SIZE[0], height=OUTPUT_SIZE[1], fps=FPS,
            fmt=pyvirtualcam.PixelFormat.BGR, backend="obs",
        ))
    except (ImportError, OSError, RuntimeError) as error:
        print(
            f"OBS Virtual Camera unavailable ({error}). " + (
                "Install OBS Studio 30+ (it registers the virtual camera), make sure OBS itself isn't "
                "running its virtual camera, and relaunch with --vcam."
                if WINDOWS else
                "Open OBS 30+, click Start Virtual Camera and approve the camera extension in macOS "
                "if prompted. Then stop the virtual camera, quit OBS, and relaunch with --vcam."
            ) + " Continuing without it.",
            file=sys.stderr,
        )
        return None
    print(f"Sending memes to {camera.device}.", file=sys.stderr)
    return camera


class Calibration:
    def __init__(self, now):
        self.started = now
        self.samples = []
        self.baseline = None

    def update(self, metrics, now):
        if self.baseline is None:
            if metrics is not None:
                self.samples.append(metrics)
            if now - self.started >= CONFIG["calibration_seconds"]:
                self.baseline = neutral_baseline(
                    self.samples if len(self.samples) >= CONFIG["calibration_min_samples"] else []
                )
        return self.baseline


def draw_camera(frame, hands, lines, *, debug=False):
    width = frame.shape[1]
    for hand in hands:
        pixels = [(round(x * width), round(y * width)) for x, y, _ in hand.landmarks]
        for a, b in HAND_EDGES:
            cv2.line(frame, pixels[a], pixels[b], (94, 236, 144), 2, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(frame, pixel, 3, (247, 247, 255), -1, cv2.LINE_AA)
    draw_text(frame, lines)
    if debug:
        draw_text(frame, [DEBUG_HINT], bottom=True)


def draw_text(frame, lines, *, bottom=False):
    if not lines:
        return
    height, width = frame.shape[:2]
    scale = max(0.42, 0.70 * width / 1280)
    thickness = max(1, round(scale * 1.5))
    padding = max(4, round(14 * scale))
    margin = max(3, padding // 2)

    def measure(line):
        # Hershey fonts cannot draw middle dots, so reserve the same space as a period.
        return cv2.getTextSize(line.replace("·", "."), DEBUG_FONT, scale, thickness)[0][0]

    available = max(1, width - 2 * (padding + margin))
    scale *= min(1, available / max(1, max(map(measure, lines))))
    (_, text_height), baseline = cv2.getTextSize("Ag", DEBUG_FONT, scale, thickness)
    row_height = text_height + baseline + max(3, round(5 * scale))
    panel_width = max(map(measure, lines)) + 2 * padding
    panel_height = row_height * len(lines) + 2 * padding
    top = max(0, height - panel_height - margin) if bottom else margin
    panel = frame[top:top + panel_height, margin:margin + panel_width]
    if panel.size == 0:
        return
    cv2.addWeighted(panel, 0.26, panel, 0, 0, dst=panel)

    for index, line in enumerate(lines):
        y = top + padding + text_height + index * row_height
        x = margin + padding
        for part_index, part in enumerate(line.split("·")):
            if part_index:
                dot_width = measure(".") - thickness
                cv2.circle(frame, (x + dot_width // 2, y - text_height // 3),
                           max(1, thickness), (255, 255, 255), -1, cv2.LINE_AA)
                x += dot_width
            cv2.putText(frame, part, (x, y), DEBUG_FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            x += measure(part) - thickness


def debug_lines(reaction, candidate, hands, metrics, baseline, current, raw_blink):
    lines = [f"{reaction}  |  detected: {candidate}  |  hands: {len(hands)}"]
    for number, hand in enumerate(hands, start=1):
        shaka = "yes" if is_shaka(hand.landmarks) else "no"
        lines.append(
            f"hand {number}  {hand.gesture} {hand.score:.2f}/{CONFIG['gesture_score']:.2f}  shaka: {shaka}"
        )
        lines.append(
            f"palm: {palm_size(hand.landmarks):.2f} "
            f"(label {CONFIG['gesture_fist_palm_width']:.2f}, geom {CONFIG['fist_palm_width']:.2f})  "
            f"fist radius: {fist_tip_ratio(hand.landmarks):.2f}/{CONFIG['fist_tip_radius']:.2f}"
        )
    if metrics is None:
        lines.append("face: missing")
    elif baseline is not None:
        jaw_delta = metrics.jaw - baseline.jaw
        lines.append(
            f"shock  jaw: {jaw_delta:.2f}/{CONFIG['shock_jaw']:.2f}  "
            f"wide: {metrics.wide - baseline.wide:.2f}/{CONFIG['shock_wide']:.2f}"
        )
        lines.append(
            f"laugh  jaw: {jaw_delta:.2f}/{CONFIG['laugh_jaw']:.2f}  "
            f"smile: {metrics.smile - baseline.smile:.2f}/{CONFIG['laugh_smile']:.2f}"
        )
        iris_delta = iris_gaze_delta(metrics, baseline)
        iris_reading = f"{iris_delta:+.2f}" if iris_delta is not None else "n/a"
        look_ratio = CONFIG["face_release_ratio"] if current == "side_eye" else 1.0
        lines.append(
            f"side eye  iris: {iris_reading}/{CONFIG['iris_delta'] * look_ratio:.2f}  "
            f"look: {metrics.look - baseline.look:+.2f}/{CONFIG['look_delta'] * look_ratio:.2f}  "
            f"blink: {metrics.blink:.2f}/{CONFIG['blink_threshold']:.2f} (raw {raw_blink:.2f})"
        )
        lines.append(f"head yaw: {metrics.yaw - baseline.yaw:+.2f}")
    return lines


def process(args, capture, tracking, camera, log=None):
    preview = not args.headless and not args.no_preview
    memes = Memes(ROOT / "memes")
    debouncer = Debouncer()
    calibration = Calibration(0.0)
    metrics = None
    start = time.monotonic()
    timestamp_ms = -1
    count = 0
    forced = None
    debug = hat = True
    marker = 0
    mark_until = 0.0
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = FPS

    while args.frames is None or count < args.frames:
        ok, frame = capture.read()
        if not ok:
            if count == 0 or not args.video:
                raise RuntimeError("Could not read a frame from the video source.")
            break

        now = count / fps if args.video else time.monotonic() - start
        timestamp_ms = max(timestamp_ms + 1, round(now * 1000))
        if args.mirror:
            frame = cv2.flip(frame, 1)
        hands, face, blendshapes = tracking.detect(frame, timestamp_ms)
        raw_metrics = face_metrics(face, blendshapes) if face else None
        baseline = calibration.update(raw_metrics, now)
        metrics = smooth_face_metrics(metrics, raw_metrics)
        raw_blink = raw_metrics.blink if raw_metrics is not None else 0.0
        current = debouncer.current
        candidate = "neutral"
        if baseline is not None:
            candidate = classify(hands, face, metrics, baseline, current, raw_blink=raw_blink)
        automatic = debouncer.update(candidate, now)
        reaction = forced or automatic
        if log is not None:
            log.write(frame_record(
                t=now, frame_index=count, frame_size=frame.shape[1::-1], reaction=reaction,
                forced=forced, candidate=candidate, debouncer=debouncer, hands=hands, face=face,
                raw=raw_metrics, smoothed=metrics, baseline=baseline, current=current,
            ), flush=(count + 1) % 30 == 0)
        meme = memes.frame(reaction, hat)

        count += 1
        if args.headless:
            print(reaction, flush=True)
        else:
            lines = ["Sit normally to calibrate"] if baseline is None else []
            if marker and time.monotonic() < mark_until:
                lines.insert(0, f"MARK {marker}")
            if preview:
                if debug:
                    lines.extend(debug_lines(reaction, candidate, hands, metrics, baseline, current, raw_blink))
                draw_camera(frame, hands, lines, debug=debug)
                cv2.imshow("Camera", frame)
            if not preview and lines:
                meme_preview = meme.copy()
                draw_text(meme_preview, lines)
            else:
                meme_preview = meme
            cv2.imshow("Meme", meme_preview)

        if camera is not None:
            camera.send(meme)
            camera.sleep_until_next_frame()

        if not args.headless:
            key = cv2.waitKey(1)
            if key == -1:
                continue
            key &= 0xff
            if log is not None:
                name = "Esc" if key == 27 else chr(key) if 32 <= key <= 126 else None
                log.event("key", t=now, frame=count - 1, key=name, code=key)
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                calibration = Calibration(now)
                metrics = None
                debouncer = Debouncer()
                if log is not None:
                    log.event("recalibrate", t=now, frame=count - 1)
            elif key == ord("d"):
                debug = not debug
                print(f"debug overlay {'on' if debug else 'off'}", flush=True)
            elif key == ord("l"):
                marker += 1
                mark_until = time.monotonic() + 1.5
                if log is not None:
                    log.event("mark", t=now, frame=count - 1, n=marker)
            elif key == ord("h"):
                hat = not hat
            elif key == ord("0"):
                forced = None
            elif 0 <= key - ord("1") < len(REACTIONS):
                forced = REACTIONS[key - ord("1")]


def open_capture(source, video):
    capture = cv2.VideoCapture(source)
    if WINDOWS and not video and not capture.isOpened():
        # Some webcam drivers only work through DirectShow. Its device order can differ from
        # Media Foundation's and include OBS Virtual Camera, so check --camera if the feed looks wrong.
        capture.release()
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    return capture


def main(argv=None):
    args = arguments(argv)
    try:
        with ExitStack() as resources:
            log = None if args.no_log else resources.enter_context(session_log(ROOT / "logs"))
            if not args.headless:
                resources.callback(cv2.destroyAllWindows)
            source = str(args.video) if args.video else args.camera
            capture = open_capture(source, args.video)
            resources.callback(capture.release)
            if not capture.isOpened():
                detail = f"video {source}" if args.video else f"camera {source}; check {CAMERA_HINT}"
                raise RuntimeError(f"Could not open {detail}.")
            if not args.video:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, OUTPUT_SIZE[0])
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, OUTPUT_SIZE[1])
                capture.set(cv2.CAP_PROP_FPS, FPS)
            tracking = Tracking(ROOT / "models", resources)
            camera = virtual_camera(resources) if args.vcam else None
            process(args, capture, tracking, camera, log)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Cat Meme Cam: {error}", file=sys.stderr)
        return 1
    return 0
