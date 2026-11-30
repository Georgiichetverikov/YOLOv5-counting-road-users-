"""Compare YOLOv5 + SORT counts with manual counts."""

import csv
from collections import Counter
from pathlib import Path

VEHICLES = {"car", "motorcycle", "bus", "truck"}
MANUAL_FILE = Path("truth/manual_counting.csv")
RESULTS = Path("results")
OUTPUT = RESULTS / "counting_evaluation.csv"

with MANUAL_FILE.open(newline="", encoding="utf-8") as f:
    reference = list(csv.DictReader(f))

rows = []

for item in reference:
    video = item["video"]
    direction = item["direction"]
    manual = int(item["count"])

    path = RESULTS / f"crossings_{video}_vertical_x050.csv"

    with path.open(newline="", encoding="utf-8") as f:
        detections = list(csv.DictReader(f))

    counts = Counter(
        row["direction"]
        for row in detections
        if row["class"] in VEHICLES
    )

    automatic = counts[direction]
    error = abs(manual - automatic)
    relative = (
        100 * error / manual
        if manual > 0 else (0.0 if error == 0 else None)
    )

    rows.append({
        "video": video,
        "direction": direction,
        "manual": manual,
        "automatic": automatic,
        "absolute_error": error,
        "relative_error_pct": (
            f"{relative:.2f}" if relative is not None else "N/A"
        ),
    })

RESULTS.mkdir(exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n=== COUNTING EVALUATION ===")
for row in rows:
    print(
        f"{row['video']:5} | {row['direction']:15} | "
        f"manual={row['manual']:2} | "
        f"automatic={row['automatic']:2} | "
        f"error={row['absolute_error']}"
    )

total_manual = sum(r["manual"] for r in rows)
total_auto = sum(r["automatic"] for r in rows)
mae = sum(r["absolute_error"] for r in rows) / len(rows)

print(f"\nManual total: {total_manual}")
print(f"Automatic total: {total_auto}")
print(f"MAE: {mae:.4f}")
print(f"Saved: {OUTPUT}")
