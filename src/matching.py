import config
import numpy as np
from numpy.typing import NDArray
from tracklet import Tracklet


def match_tracklet(
    source: Tracklet, candidates: list[Tracklet], top_k: int = 3
) -> list[tuple[Tracklet, float]]:
    if not candidates:
        return []
    scores = np.array([_score(source, c) for c in candidates], dtype=float)
    probs = _softmax(scores * 6.0)
    order = np.argsort(-probs)
    return [(candidates[i], float(probs[i])) for i in order[:top_k]]


def get_demo_probabilities(node_id: str) -> list[tuple[str, float]]:
    return list(config.hardcoded_probabilities.get(node_id, []))


def _score(a: Tracklet, b: Tracklet) -> float:
    return (
        config.clip_weight * _clip_similarity(a, b)
        + config.color_weight * _color_similarity(a, b)
        + config.size_weight * _size_similarity(a, b)
    )


def _clip_similarity(a: Tracklet, b: Tracklet) -> float:
    if not a.embeddings or not b.embeddings:
        return 0.0
    ea = np.stack(a.embeddings)
    eb = np.stack(b.embeddings)
    return float((ea @ eb.T).max())


def _color_similarity(a: Tracklet, b: Tracklet) -> float:
    if not a.bbox_history or not b.bbox_history:
        return 0.0
    ha = a.bbox_history[-1][2] * a.bbox_history[-1][3]
    hb = b.bbox_history[-1][2] * b.bbox_history[-1][3]
    if ha == 0 or hb == 0:
        return 0.0
    return float(min(ha, hb) / max(ha, hb))


def _size_similarity(a: Tracklet, b: Tracklet) -> float:
    if not a.bbox_history or not b.bbox_history:
        return 0.0
    aa = a.bbox_history[-1][2] * a.bbox_history[-1][3]
    bb = b.bbox_history[-1][2] * b.bbox_history[-1][3]
    if aa == 0 or bb == 0:
        return 0.0
    return float(min(aa, bb) / max(aa, bb))


def _softmax(x: NDArray) -> NDArray:
    e = np.exp(x - x.max())
    return e / e.sum()
