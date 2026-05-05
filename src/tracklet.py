import config
import numpy as np
from models import get_image_embeddings
from numpy.typing import NDArray
from transformers import CLIPModel, CLIPProcessor
from video import get_sub_images


class Tracklet:
    def __init__(
        self,
        stable_id: int,
        video_id: str,
        bbox_history: list[NDArray],
        embeddings: list[NDArray],
    ):
        self.stable_id = stable_id
        self.video_id = video_id
        self.bbox_history = bbox_history
        self.embeddings = embeddings

    @classmethod
    def create_all_from_tracking(
        cls,
        ids: NDArray,
        ids_recency: NDArray,
        video_id: str,
        last_stable_id: int,
    ) -> tuple[list["Tracklet"], int]:
        tracklets = []
        for slot in np.where(ids_recency == 0)[0]:
            last_stable_id += 1
            tracklets.append(
                cls(
                    stable_id=last_stable_id,
                    video_id=video_id,
                    bbox_history=[ids[slot].copy()],
                    embeddings=[],
                )
            )
        return tracklets, last_stable_id

    @classmethod
    def update_all(
        cls,
        update_list: dict[int, "Tracklet"],
        finished_list: list["Tracklet"],
        frame: NDArray,
        ids: NDArray,
        ids_recency: NDArray,
        video_id: str,
        last_stable_id: int,
        model: CLIPModel,
        processor: CLIPProcessor,
    ) -> int:
        for slot in list(update_list):
            if ids_recency[slot] == -1:
                finished_list.append(update_list.pop(slot))

        for slot in np.where(ids_recency == 0)[0]:
            slot = int(slot)
            if slot not in update_list:
                last_stable_id += 1
                update_list[slot] = cls(
                    stable_id=last_stable_id,
                    video_id=video_id,
                    bbox_history=[],
                    embeddings=[],
                )

        active_slots = [
            s
            for s in update_list
            if ids_recency[s] == 0
            and ids[s, 2] >= config.min_crop_size
            and ids[s, 3] >= config.min_crop_size
        ]
        if active_slots:
            active_boxes = np.array([ids[s] for s in active_slots])
            sub_images = get_sub_images(frame, active_boxes)
            embeddings = get_image_embeddings(model, processor, sub_images)
            for s, bbox, emb in zip(active_slots, active_boxes, embeddings):
                update_list[s].bbox_history.append(bbox)
                update_list[s].embeddings.append(emb)

        return last_stable_id

    
