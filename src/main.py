import config
from tracking import run_detection


def main() -> None:
    finished = run_detection(config.videos_dir / "traffic.mp4", node_id="A")
    print(f"finished tracklets: {len(finished)}")


if __name__ == "__main__":
    main()
