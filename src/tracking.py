import config
import cv2
import numpy as np
from models import get_clip, get_yolo_net
from numpy.typing import NDArray
from pathlib import Path
from tracklet import Tracklet
from video import get_next_frame, open_video, quitted, stop_video


def get_cars_bounding_box(
    frame: NDArray, net: cv2.dnn.Net, tolerance: float, padding: int = 0
) -> NDArray:
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    layer_names = net.getUnconnectedOutLayersNames()
    outputs = net.forward(layer_names)

    accepted: list[NDArray] = []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if class_id != 2 or confidence < 0.8:
                continue
            cx = detection[0] * width
            cy = detection[1] * height
            w = detection[2] * width
            h = detection[3] * height
            x = cx - w / 2
            y = cy - h / 2
            new_box = np.array([x, y, w, h], dtype=float)
            if accepted:
                stack = np.stack(accepted)
                if (_center_distance(new_box, stack) < tolerance).any():
                    continue
            accepted.append(new_box)

    if not accepted:
        return np.empty((0, 4), dtype=int)

    boxes = np.stack(accepted)
    boxes[:, 0] -= padding
    boxes[:, 1] -= padding
    boxes[:, 2] += 2 * padding
    boxes[:, 3] += 2 * padding
    boxes[:, 0] = np.clip(boxes[:, 0], 0, width - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, height - 1)
    boxes[:, 2] = np.minimum(boxes[:, 2], width - boxes[:, 0])
    boxes[:, 3] = np.minimum(boxes[:, 3], height - boxes[:, 1])
    boxes = boxes[(boxes[:, 2] > 0) & (boxes[:, 3] > 0)]
    return boxes.astype(int)


def _center_distance(box: NDArray, boxes: NDArray) -> NDArray:
    bx = box[0] + box[2] / 2
    by = box[1] + box[3] / 2
    cx = boxes[:, 0] + boxes[:, 2] / 2
    cy = boxes[:, 1] + boxes[:, 3] / 2
    return np.sqrt((bx - cx) ** 2 + (by - cy) ** 2)


def track_ids(
    boxes: NDArray,
    ids: NDArray,
    ids_recency: NDArray,
    tolerance: float,
    object_wait: int,
) -> NDArray:
    assigned = np.full(len(boxes), -1, dtype=int)
    ids_recency[ids_recency >= 0] += 1
    used: set[int] = set()
    for i, box in enumerate(boxes):
        candidates = np.array([s for s in np.where(ids_recency >= 0)[0] if s not in used])
        if len(candidates) > 0:
            distances = _center_distance(box, ids[candidates])
            best = int(np.argmin(distances))
            if distances[best] < tolerance:
                slot = int(candidates[best])
                ids[slot] = box
                ids_recency[slot] = 0
                assigned[i] = slot
                used.add(slot)
                continue
        empty = np.where(ids_recency == -1)[0]
        if len(empty) == 0:
            continue
        slot = int(empty[0])
        ids[slot] = box
        ids_recency[slot] = 0
        assigned[i] = slot
        used.add(slot)
    ids_recency[ids_recency > object_wait] = -1
    return assigned


def display(
    frame: NDArray,
    green_boxes: NDArray,
    blue_boxes: NDArray,
    green_labels: list[str],
    window_name: str = "tracking",
) -> None:
    out = frame.copy()
    for box in blue_boxes:
        x, y, w, h = (int(v) for v in box)
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 160, 60), 1)
    for box, label in zip(green_boxes, green_labels):
        x, y, w, h = (int(v) for v in box)
        cv2.rectangle(out, (x, y), (x + w, y + h), (90, 230, 120), 2)
        lines = label.split("\n")
        for j, line in enumerate(lines):
            text_y = max(y - 6 - 14 * (len(lines) - 1 - j), 12)
            cv2.putText(
                out,
                line,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (90, 230, 120),
                1,
                cv2.LINE_AA,
            )
    cv2.imshow(window_name, out)


def run_detection(video_path: Path, node_id: str) -> list[Tracklet]:
    cap = open_video(video_path)
    if not cap.isOpened():
        print(f"could not open {video_path}")
        return []
    net = get_yolo_net()
    model, processor = get_clip()
    ids = np.zeros((config.max_tracking_slots, 4), dtype=int)
    ids_recency = np.full(config.max_tracking_slots, -1, dtype=int)
    previous_boxes = np.empty((0, 4), dtype=int)
    update_list: dict[int, Tracklet] = {}
    finished_list: list[Tracklet] = []
    last_stable_id = 0
    frame_index = 0
    window_name = f"Live: {node_id}"

    while True:
        frame = get_next_frame(cap)
        if frame is None:
            break

        if frame_index % config.detect_every_n_frames == 0:
            boxes = get_cars_bounding_box(
                frame,
                net,
                tolerance=config.detection_tolerance,
                padding=config.detection_padding,
            )
            assigned = track_ids(
                boxes,
                ids,
                ids_recency,
                tolerance=config.tracking_tolerance,
                object_wait=config.object_wait_frames,
            )
            last_stable_id = Tracklet.update_all(
                update_list,
                finished_list,
                frame,
                ids,
                ids_recency,
                node_id,
                last_stable_id,
                model,
                processor,
            )

            stacked = {
                s: np.stack(t.embeddings) for s, t in update_list.items() if t.embeddings
            }
            labels = []
            for aid in assigned:
                if aid not in update_list:
                    labels.append("#?")
                    continue
                t = update_list[aid]
                own = stacked.get(aid)
                if own is not None and len(own) >= 2:
                    sims = own @ own.T
                    self_sim = (sims.sum() - len(own)) / (len(own) * (len(own) - 1))
                else:
                    self_sim = float("nan")
                labels.append(f"#{t.stable_id}\nsim:{self_sim:.2f}")

            display(frame, boxes, previous_boxes, labels, window_name=window_name)
            previous_boxes = boxes
            if quitted():
                break

        frame_index += 1

    stop_video(cap)
    finished_list.extend(update_list.values())
    return finished_list
