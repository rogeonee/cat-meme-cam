# Cat Meme Cam

Turn your webcam reactions into Christmas cat memes. Camera shows the mirrored feed, tracked hands, and detection metrics. Meme shows the 1280×720 output.

## Run on macOS

```sh
brew install python@3.12
./run.sh
```

The launcher creates `.venv`, installs the pinned packages, and downloads the MediaPipe Gesture Recognizer and Face Landmarker models into `models/` on the first camera or video run. Allow Camera access for the terminal if macOS prompts. Sit normally facing the camera for the first second to calibrate.

| Key | Action |
| --- | --- |
| Q or Esc | Quit |
| C | Recalibrate |
| D | Toggle the Camera debug overlay and print its state in the terminal |
| L | Add a numbered marker to the session log and briefly show it on the preview |
| H | Toggle the Santa hat |
| 1–9 | Force neutral, fist, finger guns, um actually, shush, side eye, shock, pointing and laughing, or shaka |
| 0 | Return to automatic reactions |

Use `--camera N` to switch cameras, `--no-mirror` to turn off mirroring, or `--no-preview` to show only Meme. Test a recording with `./run.sh --video clip.mp4 --headless --frames 60`. Run the classifier tests with `.venv/bin/python -m pytest`.

Each run writes detection measurements, actual frame dimensions, and keyboard events to `logs/session-YYYYMMDD-HHMMSS.jsonl`. The terminal prints the path when the run starts and ends. Press L just before trying a gesture to mark its location in the log. Use `--no-log` to disable logging.

## Run on Windows

```bat
winget install Python.Python.3.12
run.cmd
```

In PowerShell, type `.\run.cmd`. PowerShell doesn't run files from the current folder without the `.\` prefix and looks for `run.cmd` on your PATH instead. Some installers, nvm-windows among them, leave an unrelated `run.cmd` there.

Python 3.13 also works. If you only have 3.13, create the venv yourself with `py -3.13 -m venv .venv` before the first run, and `run.cmd` will use it.

`run.cmd` takes the same flags as `./run.sh` and keeps its venv in `.venv\Scripts`. Use 64-bit Python, including on ARM laptops, because OpenCV and pyvirtualcam ship only x64 Windows wheels. If the camera won't open, turn on **Let desktop apps access your camera** in Settings → Privacy & security → Camera and close any other app that's using the camera. Keep the folder on an ASCII-only path. OpenCV's cat-face hat detector can't load from a path with non-ASCII characters in it.

The models download on the first run.

## Use in Teams, Zoom, or Meet

Install OBS Studio 30+. Open it once and click **Start Virtual Camera**. If macOS blocks the camera extension, allow **OBS Virtual Camera** in System Settings → General → Login Items & Extensions → Camera Extensions. On older macOS versions check Privacy & Security. Once it starts, click **Stop Virtual Camera** and quit OBS.

On Windows, install OBS with `winget install --id OBSProject.OBSStudio --exact` or the installer from obsproject.com. Installing it registers the virtual camera (you need admin rights). You don't have to open OBS, and OBS must not be running its own virtual camera at the same time. Run `.\run.cmd --vcam`, and run only one copy, because only one app can send to the virtual camera. If `--camera 0` picks up OBS Virtual Camera instead of your webcam, try `--camera 1`.

Teams on Windows:

- **The desktop app** lists cameras only when it starts. After installing OBS, right-click the Teams icon in the system tray and choose **Quit**. Closing the window isn't enough. Then reopen Teams.
- **Teams in a browser** may say *Your camera is already in use by another app*. That means it is trying to open your real webcam, which Cat Meme Cam is using. Pick **OBS Virtual Camera** from the camera list next to the camera button. You don't need Windows' *Allow multiple apps to use the camera* setting.

Run `./run.sh --vcam` and select **OBS Virtual Camera** in Teams device settings or the meeting app's camera picker.

## Customize

Use `memes/<reaction>.png` or put multiple images in `memes/<reaction>/`. Reaction names are `neutral`, `fist`, `finger_guns`, `um_actually`, `shush`, `side_eye`, `shock`, `point_laugh`, and `shaka`. For `point_laugh`, point an index finger at the camera while laughing. For `shaka`, extend your thumb and pinky and fold your index, middle, and ring fingers. PNG, JPEG, WebP, and the first frame of a GIF are supported. The app picks a random image when entering a reaction and draws a cat card when no image is usable.

Santa hats: `memes/hats.json` maps `reaction/file` to `[centre x, hat-band y, width]` as fractions of the image, or `null` for no hat. Unlisted images get no hat if their name contains santa/christmas/xmas; otherwise OpenCV's cat-face detector places it, and failing that it goes at the top centre.

Edit `CONFIG` in `catcam/detect.py` to tune detection. Fist and raised-index reactions accept either a confident recognizer label or matching hand geometry. Side eye compares smoothed iris and eye-look signals against the raw calibration medians. Both signals must pass their thresholds and point the same way; head turns are allowed (a real side-eye usually turns the head against the gaze), and blinking suppresses detection. Every run writes a per-frame log to `logs/` for tuning. A new reaction takes five consecutive frames to confirm, and returning to neutral takes twelve. The Camera debug lines show gesture scores, fist geometry, and face measurements alongside their thresholds.

When reactions overlap, the priority is shush, finger guns, shaka, um actually, pointing and laughing, fist, shock, side eye, then neutral.
