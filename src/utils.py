import cv2
from pathlib import Path
from tqdm import trange


def split_video_horizontally(
    video_path: str, splits: list[float], num_frames: int | None = None
) -> list[Path]:
    return _split_video(video_path, splits, axis=0, num_frames=num_frames)


def split_video_vertically(
    video_path: str, splits: list[float], num_frames: int | None = None
) -> list[Path]:
    return _split_video(video_path, splits, axis=1, num_frames=num_frames)


def _split_video(
    video_path: str, splits: list[float], axis: int, num_frames: int | None
) -> list[Path]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    full = height if axis == 0 else width
    boundaries = [0] + [int(s * full) for s in splits] + [full]

    output_dir = Path.cwd() / "data" / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    output_paths = [output_dir / f"{stem}-split{i + 1}.mp4" for i in range(len(boundaries) - 1)]
    sizes = [
        (width, boundaries[i + 1] - boundaries[i])
        if axis == 0
        else (boundaries[i + 1] - boundaries[i], height)
        for i in range(len(boundaries) - 1)
    ]
    writers = [cv2.VideoWriter(str(p), fourcc, fps, s) for p, s in zip(output_paths, sizes)]

    total = num_frames if num_frames is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for _ in trange(total):
        ret, frame = cap.read()
        if not ret:
            break
        for i, writer in enumerate(writers):
            if axis == 0:
                writer.write(frame[boundaries[i] : boundaries[i + 1], :])
            else:
                writer.write(frame[:, boundaries[i] : boundaries[i + 1]])

    cap.release()
    for writer in writers:
        writer.release()

    return output_paths


if __name__ == "__main__":
    paths = split_video_horizontally("videos/traffic.mp4", [0.5], num_frames=1000)
    print(paths)
