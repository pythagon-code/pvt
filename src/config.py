from pathlib import Path


root = Path(__file__).resolve().parent.parent
exports_dir = root / "exports"
images_dir = root / "images"
videos_dir = root / "videos"
data_videos_dir = root / "data" / "videos"

map_png = images_dir / "map.png"
yolo_cfg = exports_dir / "yolov3.cfg"
yolo_weights = exports_dir / "yolov3.weights"

demo_mode = True

intersections = [
    {
        "id": "A",
        "name": "Main & 1st",
        "pos": (-3.2, 2.4),
        "video": videos_dir / "traffic.mp4",
    },
    {
        "id": "B",
        "name": "Main & 2nd",
        "pos": (3.0, 1.6),
        "video": data_videos_dir / "traffic-split1.mp4",
    },
    {
        "id": "C",
        "name": "Park Ave",
        "pos": (0.4, -2.8),
        "video": data_videos_dir / "traffic-split2.mp4",
    },
    {
        "id": "D",
        "name": "River Rd",
        "pos": (-2.6, -2.0),
        "video": videos_dir / "traffic.mp4",
    },
]

hardcoded_probabilities = {
    "A": [("B", 0.72), ("C", 0.18), ("D", 0.07), ("?", 0.03)],
    "B": [("C", 0.64), ("D", 0.21), ("A", 0.10), ("?", 0.05)],
    "C": [("D", 0.58), ("A", 0.27), ("B", 0.09), ("?", 0.06)],
    "D": [("A", 0.66), ("B", 0.19), ("C", 0.11), ("?", 0.04)],
}

hardcoded_vehicle_id = 7

detect_every_n_frames = 5
tracking_tolerance = 50.0
detection_tolerance = 30.0
detection_padding = 10
object_wait_frames = 3
max_tracking_slots = 200
min_crop_size = 16

clip_weight = 0.70
color_weight = 0.20
size_weight = 0.10

theme_bg = (8, 12, 22)
theme_panel = (16, 24, 40)
theme_cyan = (90, 220, 255)
theme_dim_cyan = (40, 110, 140)
theme_text = (255, 245, 200)
theme_accent = (255, 180, 90)
theme_node = (255, 80, 200)
theme_node_dim = (160, 40, 120)
theme_title = (255, 230, 80)
