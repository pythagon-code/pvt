import config
import cv2
from numpy.typing import NDArray
from pathlib import Path


def open_video(filename_or_path: str | Path) -> cv2.VideoCapture:
    p = Path(filename_or_path)
    if not p.is_absolute():
        p = config.videos_dir / filename_or_path
    return cv2.VideoCapture(str(p))


def get_next_frame(cap: cv2.VideoCapture) -> NDArray | None:
    ret, frame = cap.read()
    return frame if ret else None


def quitted() -> bool:
    return cv2.waitKey(1) & 0xFF == ord("q")


def stop_video(cap: cv2.VideoCapture) -> None:
    cap.release()
    cv2.destroyAllWindows()


def get_sub_images(frame: NDArray, boxes: NDArray) -> list[NDArray]:
    height, width = frame.shape[:2]
    sub_images = []
    for x, y, w, h in boxes:
        x1 = max(int(x), 0)
        y1 = max(int(y), 0)
        x2 = min(int(x + w), width)
        y2 = min(int(y + h), height)
        sub_images.append(frame[y1:y2, x1:x2])
    return sub_images
