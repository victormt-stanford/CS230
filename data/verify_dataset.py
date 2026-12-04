"""Independent check of the YOLO and COCO labels.

Shares no code with build_dataset.py. It reads the label files as a training
framework would, draws them, and compares the two formats box by box.

Usage:
    pip install pillow pyyaml          # pycocotools is optional
    python verify_dataset.py PHMI_dataset.zip     # a zip (unzipped next to it)
    python verify_dataset.py PHMI_dataset         # or the unzipped folder
    python verify_dataset.py                      # or run it from inside the folder

Output:
    verify/<image>_check.png   left = YOLO boxes, right = COCO boxes (only with --images)
    verify/report.txt          problems found (empty "PROBLEMS" section = pass)
"""
import json
import os
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

ROOT = None   # dataset folder, set in main()
OUT = None


def find_dataset(arg):
    """Accept a dataset folder, a parent folder, or a .zip; return the folder with data.yaml."""
    import zipfile
    path = os.path.abspath(arg)
    if not os.path.exists(path):
        sys.exit(f"Not found: {path}")
    if zipfile.is_zipfile(path):
        dest = os.path.splitext(path)[0] + "_unzipped"
        if not os.path.isdir(dest):
            with zipfile.ZipFile(path) as z:
                z.extractall(dest)
            print(f"Unzipped to {dest}")
        path = dest
    for folder, _dirs, files in os.walk(path):
        if "data.yaml" in files and any(f.startswith("annotations") and f.endswith("coco.json") for f in files):
            return folder
    sys.exit(f"No data.yaml + annotations_coco.json found in {path}\n"
             "Pass the PHMI_dataset folder or the PHMI_dataset.zip file.")
IOU_MATCH = 0.95        # YOLO and COCO boxes for the same object should agree this well
SAVE_IMAGES = "--images" in sys.argv   # side-by-side pictures (slow on big datasets)
MIN_SIDE_PX = 6         # boxes thinner than this are probably mistakes


def load_yaml_names(path):
    """Read class names from data.yaml (uses PyYAML if present, else a tiny parser)."""
    try:
        import yaml
        with open(path) as f:
            names = yaml.safe_load(f)["names"]
        return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    except ImportError:
        names, inside = {}, False
        for line in open(path):
            if line.strip().startswith("names:"):
                inside = True
                continue
            if inside and ":" in line and line.startswith("  "):
                k, v = line.split(":", 1)
                names[int(k)] = v.strip()
        return [names[i] for i in sorted(names)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def color_for(i):
    palette = ["#e00000", "#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#8c564b", "#d62790",
               "#17becf", "#bcbd22", "#555555", "#0050a0", "#ff00ff", "#7f7f7f"]
    return palette[i % len(palette)]


def draw(im, boxes, names, title):
    im = im.copy()
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    for cls, (x1, y1, x2, y2) in boxes:
        c = color_for(cls)
        d.rectangle([x1, y1, x2, y2], outline=c, width=3)
        d.text((x1, max(0, y1 - 12)), names[cls], fill=c, font=font)
    d.rectangle([0, 0, 420, 40], fill="black")
    d.text((10, 12), title, fill="white", font=font)
    return im


def check_split(split, coco, coco_path, names, notes):
    problems = []

    # --- COCO structure -------------------------------------------------------
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    if min(cat_names) != 1:
        problems.append("COCO category ids must start at 1 (0 is background for Faster R-CNN)")
    for cid, n in cat_names.items():
        if cid - 1 >= len(names) or names[cid - 1] != n:
            problems.append(f"COCO category {cid} '{n}' does not match YOLO class {cid - 1}")
    ann_ids = [a["id"] for a in coco["annotations"]]
    if len(ann_ids) != len(set(ann_ids)):
        problems.append("Duplicate COCO annotation ids")
    try:
        from pycocotools.coco import COCO
        COCO(coco_path)
        notes.append("pycocotools loaded the COCO file without errors")
    except ImportError:
        notes.append("pycocotools not installed - skipped its loader check (optional)")
    except Exception as e:
        problems.append(f"pycocotools failed to load COCO file: {e}")

    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)

    counts = Counter()
    for img in coco["images"]:
        fname = img["file_name"]
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(ROOT, "images", split, fname)
        lbl_path = os.path.join(ROOT, "labels", split, stem + ".txt")
        if not os.path.exists(img_path):
            problems.append(f"{fname}: image file missing")
            continue
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        if (W, H) != (img["width"], img["height"]):
            problems.append(f"{fname}: COCO says {img['width']}x{img['height']}, file is {W}x{H}")

        # --- YOLO boxes -------------------------------------------------------
        yolo = []
        if not os.path.exists(lbl_path):
            problems.append(f"{fname}: YOLO label file missing")
        else:
            for n, line in enumerate(open(lbl_path), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    problems.append(f"{stem}.txt line {n}: expected 5 values, got {len(parts)}")
                    continue
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                if not 0 <= cls < len(names):
                    problems.append(f"{stem}.txt line {n}: class {cls} out of range")
                    continue
                if not all(0 < v <= 1 for v in (cx, cy, w, h)):
                    problems.append(f"{stem}.txt line {n}: values must be normalised 0-1")
                box = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
                if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
                    problems.append(f"{stem}.txt line {n}: box extends outside the image")
                yolo.append((cls, box))

        # --- COCO boxes -------------------------------------------------------
        cocob = []
        for a in by_image.get(img["id"], []):
            x, y, w, h = a["bbox"]
            cocob.append((a["category_id"] - 1, (x, y, x + w, y + h)))
            tag = a.get("attributes", {}).get("tag", "?")
            if w < MIN_SIDE_PX or h < MIN_SIDE_PX:
                problems.append(f"{fname}: {cat_names[a['category_id']]} '{tag}' is only {w:.0f}x{h:.0f} px")

        # --- compare the two formats -----------------------------------------
        if len(yolo) != len(cocob):
            problems.append(f"{fname}: YOLO has {len(yolo)} boxes, COCO has {len(cocob)}")
        unmatched = list(cocob)
        for cls, box in yolo:
            best = max(unmatched, key=lambda c: iou(c[1], box) if c[0] == cls else -1, default=None)
            if best is None or best[0] != cls or iou(best[1], box) < IOU_MATCH:
                problems.append(f"{fname}: YOLO {names[cls]} at {[round(v) for v in box]} has no matching COCO box")
            else:
                unmatched.remove(best)
        for cls, box in unmatched:
            problems.append(f"{fname}: COCO {names[cls]} at {[round(v) for v in box]} has no matching YOLO box")

        counts.update(names[c] for c, _ in yolo)
        if SAVE_IMAGES:
            left = draw(im, yolo, names, f"YOLO  {stem}  ({len(yolo)} boxes)")
            right = draw(im, cocob, names, f"COCO  {stem}  ({len(cocob)} boxes)")
            sheet = Image.new("RGB", (W * 2 + 20, H), "white")
            sheet.paste(left, (0, 0))
            sheet.paste(right, (W + 20, 0))
            sheet.save(os.path.join(OUT, f"{stem}_check.png"))

    return problems, counts


def main():
    global ROOT, OUT
    here = os.path.dirname(os.path.abspath(__file__))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ROOT = find_dataset(args[0] if args else here)
    OUT = os.path.join(ROOT, "verify")
    print(f"Checking dataset in {ROOT}\n")
    os.makedirs(OUT, exist_ok=True)
    names = load_yaml_names(os.path.join(ROOT, "data.yaml"))
    import glob
    problems, notes = [], []
    counts = Counter()
    splits = []
    for path in sorted(glob.glob(os.path.join(ROOT, "annotations*coco.json"))):
        base = os.path.basename(path)
        split = base[len("annotations_"):-len("_coco.json")] if base != "annotations_coco.json" else "train"
        splits.append((split, path))
    total_images = 0
    for split, coco_path in splits:
        coco = json.load(open(coco_path))
        total_images += len(coco["images"])
        problems_split, counts_split = check_split(split, coco, coco_path, names, notes)
        problems += problems_split
        counts.update(counts_split)
    coco = {"images": [None] * total_images}
    # --- report ---------------------------------------------------------------
    lines = ["DATASET CHECK", "=" * 40,
             f"images: {len(coco['images'])}   boxes: {sum(counts.values())}", "",
             "Boxes per class:"]
    lines += [f"  {n:<22}{counts.get(n, 0)}" for n in names]
    empty = [n for n in names if counts.get(n, 0) == 0]
    if empty:
        lines += ["", "Classes with no examples yet: " + ", ".join(empty)]
    lines += ["", "Notes:"] + [f"  {n}" for n in notes]
    lines += ["", f"PROBLEMS ({len(problems)}):"] + [f"  - {p}" for p in problems]
    lines += ["", "RESULT: PASS" if not problems else "RESULT: FIX THE PROBLEMS ABOVE"]
    report = "\n".join(lines)
    open(os.path.join(OUT, "report.txt"), "w").write(report + "\n")
    print(report)
    print(f"\nReport written to {OUT}" + ("" if SAVE_IMAGES else "  (add --images for side-by-side pictures)"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
