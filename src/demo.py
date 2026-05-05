import config
import cv2
from matching import match_tracklet
from PIL import Image
from pathlib import Path
from tracking import run_detection
from ui import DetailPanel, IntersectionNode, ProbabilityLine, make_mode_indicator, make_title
from ursina import (
    Entity,
    Texture,
    Ursina,
    application,
    camera,
    color,
    held_keys,
    time,
    window,
)
from video import get_next_frame, open_video, quitted, stop_video


application.asset_folder = config.images_dir
app = Ursina()
window.title = "Probabilistic Vehicle Tracking"
window.color = color.rgb(*config.theme_bg)
window.fps_counter.enabled = False
window.exit_button.visible = False

camera.orthographic = True
camera.fov = 8

if config.map_png.exists():
    map_texture = Texture(Image.open(str(config.map_png)))
    Entity(model="quad", texture=map_texture, scale=(15, 15), position=(0, 0, 1))
else:
    Entity(model="quad", color=color.rgb(*config.theme_panel), scale=(15, 15), position=(0, 0, 1))

title, subtitle = make_title()
mode_indicator = make_mode_indicator()
detail_panel = DetailPanel(ui_parent=camera.ui)

state = {
    "selected": config.intersections[0]["id"],
    "demo_mode": config.demo_mode,
    "lines": [],
    "tracklets_by_node": {i["id"]: [] for i in config.intersections},
}


def refresh_mode_indicator() -> None:
    label = "DEMO MODE" if state["demo_mode"] else "LIVE MODE"
    mode_indicator.text = f"[ M ] {label}"


def select_node(node_id: str) -> None:
    state["selected"] = node_id
    for n in nodes:
        n.set_selected(n.node_id == node_id)


def open_intersection(node_id: str) -> None:
    select_node(node_id)
    info = next(i for i in config.intersections if i["id"] == node_id)
    video_path: Path = info["video"]
    if not video_path.exists():
        print(f"video missing: {video_path}")
        return
    if state["demo_mode"]:
        cap = open_video(video_path)
        win = f"Live: {node_id}"
        while True:
            frame = get_next_frame(cap)
            if frame is None:
                break
            cv2.imshow(win, frame)
            if quitted():
                break
        stop_video(cap)
        return
    finished = run_detection(video_path, node_id)
    state["tracklets_by_node"][node_id].extend(finished)


def clear_lines() -> None:
    for line in state["lines"]:
        line.disable()
    state["lines"] = []


def show_probabilities(node_id: str) -> None:
    clear_lines()
    if state["demo_mode"]:
        probs = config.hardcoded_probabilities.get(node_id, [])
    else:
        sources = state["tracklets_by_node"].get(node_id, [])
        if not sources:
            probs = config.hardcoded_probabilities.get(node_id, [])
        else:
            source = sources[-1]
            buckets: dict[str, list] = {i["id"]: [] for i in config.intersections}
            for nid, tracks in state["tracklets_by_node"].items():
                if nid == node_id:
                    continue
                buckets[nid].extend(tracks)
            scored: list[tuple[str, float]] = []
            for nid, tracks in buckets.items():
                if not tracks:
                    scored.append((nid, 0.0))
                    continue
                top = match_tracklet(source, tracks, top_k=1)
                scored.append((nid, top[0][1] if top else 0.0))
            scored.append(("?", 0.05))
            total = sum(p for _, p in scored)
            probs = [(n, p / total) for n, p in scored] if total > 0 else []

    info = next(i for i in config.intersections if i["id"] == node_id)
    sx, sy = info["pos"]
    detail_lines = [f"Vehicle #{config.hardcoded_vehicle_id}", f"Origin: {info['name']}", "Likely Seen Next:"]
    for target_id, prob in probs:
        if target_id == "?":
            detail_lines.append(f"Unknown ({prob * 100:.0f}%)")
            continue
        target_info = next((i for i in config.intersections if i["id"] == target_id), None)
        if target_info is None:
            continue
        tx, ty = target_info["pos"]
        line = ProbabilityLine(
            start=(sx, sy, -0.05),
            end=(tx, ty, -0.05),
            probability=prob,
            label=f"{node_id}  {target_id}  {prob * 100:.0f}%",
        )
        state["lines"].append(line)
        detail_lines.append(f"{target_info['name']} ({prob * 100:.0f}%)")
    detail_panel.show(detail_lines)


nodes: list[IntersectionNode] = []
for intersection in config.intersections:
    nodes.append(
        IntersectionNode(
            name=intersection["name"],
            node_id=intersection["id"],
            x=intersection["pos"][0],
            y=intersection["pos"][1],
            on_select=open_intersection,
        )
    )

select_node(state["selected"])
refresh_mode_indicator()


def update():
    speed = 0.4 * camera.fov
    if held_keys["w"] or held_keys["up arrow"]:
        camera.y += speed * time.dt
    if held_keys["s"] or held_keys["down arrow"]:
        camera.y -= speed * time.dt
    if held_keys["a"] or held_keys["left arrow"]:
        camera.x -= speed * time.dt
    if held_keys["d"] or held_keys["right arrow"]:
        camera.x += speed * time.dt


def input(key):
    if key == "scroll up":
        camera.fov = max(2, camera.fov - 0.5)
    elif key == "scroll down":
        camera.fov = min(20, camera.fov + 0.5)
    elif key == "space":
        show_probabilities(state["selected"])
    elif key == "tab":
        order = [i["id"] for i in config.intersections]
        idx = order.index(state["selected"])
        select_node(order[(idx + 1) % len(order)])
    elif key == "r":
        clear_lines()
        detail_panel.hide()
    elif key == "m":
        state["demo_mode"] = not state["demo_mode"]
        refresh_mode_indicator()
    elif key == "escape":
        application.quit()


app.run()
