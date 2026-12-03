"""Unicode-safe OpenCV image export on Windows; identical in-memory encoder."""
from pathlib import Path
import cv2


def write_image(path,pixels,params=None):
    path=Path(path)
    ok,encoded=cv2.imencode(path.suffix.lower(),pixels,params or [])
    if not ok:return False
    path.write_bytes(encoded.tobytes())
    return True
