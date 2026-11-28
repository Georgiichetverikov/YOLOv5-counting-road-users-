"""Compare YOLOv5 detections with manual annotations."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IOU_THRESHOLD = 0.5

CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def load_boxes(path):
    if not path.exists():
        return []

    boxes = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) < 5:
            continue
        boxes.append({
            "cls": int(values[0]),
            "xywh": list(map(float, values[1:5])),
            "conf": float(values[5]) if len(values) > 5 else 1.0,
        })
    return boxes


def to_xyxy(box):
    x, y, w, h = box
    return (
        x - w / 2, y - h / 2,
        x + w / 2, y + h / 2,
    )


def iou(box_a, box_b):
    a = to_xyxy(box_a)
    b = to_xyxy(box_b)

    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    return precision, recall, f1


results = ROOT / "results"
results.mkdir(exist_ok=True)

by_class = defaultdict(lambda: [0, 0, 0])
by_frame = []

for split in ("tune", "test"):
    folder = ROOT / "truth" / "frames" / split

    for image in sorted(folder.glob("*.png")):
        name = image.stem

        gt_path = ROOT / "truth" / "labels" / split / f"{name}.txt"
        pred_path = results / f"yolov5_{split}" / "labels" / f"{name}.txt"

        if not gt_path.exists():
            raise FileNotFoundError(f"Missing ground truth: {gt_path}")

        gt = load_boxes(gt_path)
        predictions = sorted(
            load_boxes(pred_path),
            key=lambda x: x["conf"],
            reverse=True,
        )

        matched = set()
        tp = fp = 0

        for pred in predictions:
            best_iou = 0
            best_index = -1

            for index, actual in enumerate(gt):
                if index in matched or pred["cls"] != actual["cls"]:
                    continue

                overlap = iou(pred["xywh"], actual["xywh"])

                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            if best_index >= 0 and best_iou >= IOU_THRESHOLD:
                matched.add(best_index)
                by_class[pred["cls"]][0] += 1
                tp += 1
            else:
                by_class[pred["cls"]][1] += 1
                fp += 1

        fn = len(gt) - len(matched)

        for index, actual in enumerate(gt):
            if index not in matched:
                by_class[actual["cls"]][2] += 1

        precision, recall, f1 = scores(tp, fp, fn)

        by_frame.append({
            "split": split,
            "frame": name,
            "manual": len(gt),
            "predicted": len(predictions),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

with (results / "metrics_by_frame.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=by_frame[0].keys())
    writer.writeheader()
    writer.writerows(by_frame)

class_rows = []

for cls, (tp, fp, fn) in sorted(by_class.items()):
    precision, recall, f1 = scores(tp, fp, fn)

    class_rows.append({
        "class": CLASSES.get(cls, str(cls)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    })

with (results / "metrics_by_class.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=class_rows[0].keys())
    writer.writeheader()
    writer.writerows(class_rows)

total_tp = sum(row["TP"] for row in by_frame)
total_fp = sum(row["FP"] for row in by_frame)
total_fn = sum(row["FN"] for row in by_frame)

print(f"Evaluated frames: {len(by_frame)}")
print(f"TP={total_tp}, FP={total_fp}, FN={total_fn}")

precision, recall, f1 = scores(total_tp, total_fp, total_fn)

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print("Saved results/metrics_by_frame.csv")
print("Saved results/metrics_by_class.csv")
