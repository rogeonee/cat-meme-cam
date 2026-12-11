import os
import sys

if sys.platform == "win32":
    # OpenCV's Media Foundation backend can take tens of seconds to open a webcam with hardware transforms on.
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

from catcam.app import main

if __name__ == "__main__":
    raise SystemExit(main())
