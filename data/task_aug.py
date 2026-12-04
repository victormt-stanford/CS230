import json
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
COCO_IN = HERE / "annotations_train_coco_aug.json"
TASKS_OUT = HERE / "label_studio/tasks_aug.json"

# Must match how Label Studio serves files:
# document root = ...\Check datasets, so URLs start at PHMI_full_dataset
URL_PREFIX = "/data/local-files/?d=PHMI_full_dataset/images/train/"
ONLY_AUGMENTED = True          # False = export every page (would duplicate existing tasks)
FROM_NAME, TO_NAME = "label", "image"   # must match <RectangleLabels name> and <Image name>

coco = json.load(open(COCO_IN, encoding="utf-8"))
names = {c["id"]: c["name"] for c in coco["categories"]}
anns_by_img = {}
for a in coco["annotations"]:
    anns_by_img.setdefault(a["image_id"], []).append(a)

tasks = []
for im in coco["images"]:
    if ONLY_AUGMENTED and not im.get("augmented"):
        continue
    W, H = im["width"], im["height"]
    results = []
    for a in anns_by_img.get(im["id"], []):
        x, y, w, h = a["bbox"]
        results.append({
            "from_name": FROM_NAME, "to_name": TO_NAME, "type": "rectanglelabels",
            "original_width": W, "original_height": H,
            "value": {"x": x / W * 100, "y": y / H * 100,
                      "width": w / W * 100, "height": h / H * 100,
                      "rotation": 0, "rectanglelabels": [names[a["category_id"]]]},
        })
    tasks.append({
        "data": {"image": URL_PREFIX + quote(im["file_name"]),
                 "source_pdf": im.get("source_pdf"), "page": im.get("page"),
                 "augmented": bool(im.get("augmented"))},
        "predictions": [{"model_version": "copy-paste-aug", "result": results}],
    })

json.dump(tasks, open(TASKS_OUT, "w", encoding="utf-8"), indent=2)
print(f"Wrote {len(tasks)} tasks to {TASKS_OUT}")