"""YOLOv5 + SORT: count robust, direction-aware traffic line crossings.

Run from the cv_lab project containing yolov5/, sort.py, yolov5s.pt, data/.
Examples:
  python tracking_sort_v3.py --source data/tune.mp4 --max-frames 600 --orientation vertical --line-x 0.55 --count-classes car,motorcycle,bus,truck
  python tracking_sort_v3.py --source data/test.mp4 --max-frames 600 --orientation horizontal --line-y 0.68 --count-classes person,bicycle
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from sort import Sort

ROOT = Path(__file__).resolve().parent
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COLORS = {0: (50, 90, 245), 1: (0, 220, 240), 2: (90, 210, 50),
          3: (200, 100, 255), 5: (255, 150, 20), 7: (255, 220, 70)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/tune.mp4", help="Video path")
    parser.add_argument("--max-frames", type=int, default=600, help="0 = full video")
    parser.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    parser.add_argument("--line-x", type=float, default=0.55, help="Vertical line position 0..1")
    parser.add_argument("--line-y", type=float, default=0.68, help="Horizontal line position 0..1")
    parser.add_argument("--count-classes", default="car,motorcycle,bus,truck",
                        help="Comma-separated object classes to count; all classes are still drawn")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--hysteresis-px", type=int, default=8,
                        help="Dead band on each side of the counting line (pixels)")
    parser.add_argument("--stable-frames", type=int, default=3,
                        help="Consecutive observations required to confirm a side change")
    parser.add_argument("--anchor", choices=("bottom", "center"), default="bottom",
                        help="Point used for horizontal crossing: box bottom or vertical center")
    parser.add_argument("--x-min", type=float, default=0.0,
                        help="Minimum normalized X coordinate for horizontal count")
    parser.add_argument("--x-max", type=float, default=1.0,
                        help="Maximum normalized X coordinate for horizontal count")
    args = parser.parse_args()

    if not (0 < args.line_x < 1 and 0 < args.line_y < 1):
        parser.error("--line-x and --line-y must be in (0, 1)")
    if args.max_frames < 0:
        parser.error("--max-frames must be >= 0")
    if args.hysteresis_px < 0 or args.stable_frames < 1:
        parser.error("--hysteresis-px must be >= 0 and --stable-frames >= 1")
    if not (0 <= args.x_min < args.x_max <= 1):
        parser.error("--x-min and --x-max must satisfy 0 <= min < max <= 1")
    requested = {name.strip() for name in args.count_classes.split(",") if name.strip()}
    valid = set(CLASSES.values())
    if not requested or requested - valid:
        parser.error(f"Invalid --count-classes; choose from {', '.join(sorted(valid))}")

    source = Path(args.source)
    if not source.is_absolute():
        source = ROOT / source
    repo, weights = ROOT / "yolov5", ROOT / "yolov5s.pt"
    for needed in (source, repo / "hubconf.py", weights, ROOT / "sort.py"):
        if not needed.exists():
            raise FileNotFoundError(f"Required file not found: {needed}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width, height = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions")
    line = int((width * args.line_x) if args.orientation == "vertical"
               else (height * args.line_y))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True, parents=True)
    axis = "x" if args.orientation == "vertical" else "y"

    line_ratio = args.line_x if args.orientation == "vertical" else args.line_y
    suffix = f"{args.orientation}_{axis}{round(line_ratio * 100):03d}"

    out_video = out_dir / f"tracking_{source.stem}_{suffix}.mp4"
    out_csv = out_dir / f"crossings_{source.stem}_{suffix}.csv"

    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to open output video writer")

    print("Loading local YOLOv5 model...")
    model = torch.hub.load(str(repo), "custom", path=str(weights), source="local", device="cpu")
    model.conf, model.iou, model.classes = args.conf, 0.45, list(CLASSES)
    trackers = {cls: Sort(max_age=15, min_hits=3, iou_threshold=0.3) for cls in CLASSES}
    # Stable side per (class, track ID). The initial side is learned,
    # not counted; a real crossing needs confirmed observations on both sides.
    side_states: dict[tuple[int, int], dict[str, int]] = {}
    last_events: dict[tuple[int, int], int] = {}
    counted: set[tuple[int, int]] = set()
    seen: dict[str, set[int]] = defaultdict(set)
    totals: Counter[str] = Counter()
    by_direction: Counter[tuple[str, str]] = Counter()
    events: list[list[object]] = []
    processed = 0

    try:
        while True:
            if args.max_frames and processed >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            processed += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with torch.inference_mode():
                detection = model(rgb, size=640).xyxy[0].detach().cpu().numpy()

            if args.orientation == "vertical":
                cv2.line(frame, (line, 0), (line, height - 1), (0, 255, 255), 2)
                cv2.putText(frame, "COUNT LINE: vertical", (max(8, line - 180), 65),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
            else:
                cv2.line(frame, (0, line), (width - 1, line), (0, 255, 255), 2)
                cv2.putText(frame, "COUNT LINE: horizontal", (10, max(65, line - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)

            for cls_id, label in CLASSES.items():
                rows = detection[detection[:, 5].astype(int) == cls_id]
                tracker_in = (np.asarray(rows[:, :5], dtype=np.float64)
                              if len(rows) else np.empty((0, 5), dtype=np.float64))
                # Update every tracker's state on every video frame.
                tracks = trackers[cls_id].update(tracker_in)
                for x1, y1, x2, y2, raw_id in tracks:
                    track_id = int(raw_id)
                    key = (cls_id, track_id)
                    seen[label].add(track_id)
                    # For vertical lines, follow the horizontal box center.
                    # For horizontal lines, use bottom-center (ground contact)
                    # by default; --anchor center is useful for comparisons.
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2) if args.anchor == "center" else int(y2)
                    position = cx if args.orientation == "vertical" else cy

                    side = (-1 if position < line - args.hysteresis_px else
                            1 if position > line + args.hysteresis_px else 0)
                    state = side_states.setdefault(key, {"stable": 0, "candidate": 0, "runs": 0})
                    if side == 0:
                        # Stay undecided inside the dead band; do not generate events.
                        state["candidate"] = 0
                        state["runs"] = 0
                    else:
                        if side == state["candidate"]:
                            state["runs"] += 1
                        else:
                            state["candidate"] = side
                            state["runs"] = 1
                        if state["runs"] >= args.stable_frames and side != state["stable"]:
                            previous_stable = state["stable"]
                            state["stable"] = side
                            inside_horizontal_roi = (args.orientation != "horizontal" or
                                args.x_min * width <= cx <= args.x_max * width)
                            if (previous_stable != 0 and key not in counted and
                                    label in requested and inside_horizontal_roi):
                                if args.orientation == "vertical":
                                    direction = "left_to_right" if side == 1 else "right_to_left"
                                else:
                                    direction = "down" if side == 1 else "up"
                                counted.add(key)
                                totals[label] += 1
                                by_direction[(label, direction)] += 1
                                events.append([processed, round(processed / fps, 2),
                                               label, track_id, direction])
                                last_events[key] = processed
                                print(f"CROSSING frame={processed} t={processed/fps:.2f}s "
                                      f"class={label} ID={track_id} {direction} "
                                      f"point=({cx}, {cy})")

                    color = COLORS[cls_id]
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(frame, f"{label} ID:{track_id}",
                                (max(0, int(x1)), max(65, int(y1) - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
                    # Mark confirmed crossings for 0.5 s to inspect visually.
                    if processed - last_events.get(key, -10000) < max(1, int(fps * .5)):
                        cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)
                        cv2.putText(frame, "CROSSING", (max(0, cx - 50), max(75, cy - 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)

            overlay = "  ".join(f"{name}:{totals[name]}" for name in sorted(requested))
            cv2.rectangle(frame, (0, 0), (width, 40), (25, 25, 25), -1)
            cv2.putText(frame, overlay, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        .65 if len(overlay) < 70 else .48, (255, 255, 255), 2)
            writer.write(frame)
            if processed % 60 == 0:
                print(f"Processed {processed} frames")
    finally:
        cap.release()
        writer.release()

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer_csv = csv.writer(handle)
        writer_csv.writerow(["frame", "time_s", "class", "track_id", "direction"])
        writer_csv.writerows(events)

    print("Processed frames:", processed)
    print("Video:", out_video)
    print("Crossings CSV:", out_csv)
    print("Unique tracked IDs by class:", {name: len(ids) for name, ids in seen.items()})
    print("Line crossings:", dict(totals))
    print("Crossings by direction:", {f"{name}/{direction}": n for (name, direction), n in by_direction.items()})
    print("These are preliminary counts. Verify true crossings on the video and check track-ID stability.")


if __name__ == "__main__":
    main()
