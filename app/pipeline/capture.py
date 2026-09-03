"""Camera capture: an int webcam index ("0") or an rtsp:// URL, per
Settings.camera_source -- same VideoCapture call either way, cv2 dispatches
on the string/int type.
"""

import cv2


def open_capture(source: str) -> cv2.VideoCapture:
    is_network_stream = source.lower().startswith("rtsp://")
    cap = cv2.VideoCapture(source if is_network_stream else int(source))
    if not cap.isOpened():
        raise RuntimeError(
            f"could not open camera source '{source}' -- on macOS, check "
            "System Settings > Privacy & Security > Camera has this terminal/app enabled"
        )
    return cap
