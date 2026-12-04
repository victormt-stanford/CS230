import json
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
coco = json.load(open(HERE / "annotations_train_coco.json", encoding="utf-8"))

names = {c["id"]: c["name"] for c in coco["categories"]}
boxes = Counter(a["category_id"] for a in coco["annotations"])
imgs = defaultdict(set)
for a in coco["annotations"]:
    imgs[a["category_id"]].add(a["image_id"])

print(f"{len(coco['images'])} images, {len(coco['annotations'])} boxes, {len(names)} classes\n")
print(f"{'class':40} {'boxes':>7} {'images':>7}")
for cid, name in sorted(names.items(), key=lambda kv: boxes[kv[0]]):
    print(f"{name[:40]:40} {boxes[cid]:7} {len(imgs[cid]):7}")

target = sorted(boxes.values())[len(boxes) // 2]
print(f"\nMedian boxes per class: {target}")
print("Below 25% of median:", [names[c] for c in names if boxes[c] < target * 0.25])