import config
import cv2
import torch
from numpy.typing import NDArray
from transformers import CLIPModel, CLIPProcessor


def get_yolo_net() -> cv2.dnn.Net:
    return cv2.dnn.readNet(str(config.yolo_cfg), str(config.yolo_weights))


def get_clip() -> tuple[CLIPModel, CLIPProcessor]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor


def get_image_embeddings(
    model: CLIPModel, processor: CLIPProcessor, images: list[NDArray]
) -> NDArray:
    device = next(model.parameters()).device
    rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images]
    inputs = processor(images=rgb, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(pixel_values=inputs["pixel_values"])
    feats /= feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()
