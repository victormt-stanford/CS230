"""Convert a Label Studio JSON export back into the YOLO + COCO dataset.

Class IDs come from the dataset's classes.txt, so they never change, even if
Label Studio exports labels in a different order. Images are copied from the
original dataset; only the labels are rebuilt from your corrected boxes.

Usage:
    python label_studio_to_dataset.py EXPORT.json PHMI_full_dataset PHMI_reviewed
      EXPORT.json         Label Studio: Export > JSON (not JSON-MIN)
      PHMI_full_dataset   original dataset folder (images + classes.txt)
      PHMI_reviewed       new folder to create
Then check it:
    python verify_dataset.py PHMI_reviewed
"""
import json, os, shutil, sys, urllib.parse
from collections import Counter


def pick_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    # the most recently updated annotation wins
    return max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")


def main(export, src, dst):
    names = [l.strip() for l in open(os.path.join(src, "classes.txt")) if l.strip()]
    cid = {n: i for i, n in enumerate(names)}
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists - choose a new folder name")
    for split in ("train", "val"):
        os.makedirs(os.path.join(dst, "images", split))
        os.makedirs(os.path.join(dst, "labels", split))
    for f in ("classes.txt", "data.yaml", "verify_dataset.py", "README.md"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)

    tasks = json.load(open(export))
    coco = {s: {"images": [], "annotations": [],
                "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
            for s in ("train", "val")}
    counts, unknown, skipped, ann_id = Counter(), Counter(), [], 1
    for img_id, task in enumerate(tasks, start=1):
        data = task["data"]
        path = urllib.parse.unquote(data["image"].split("?d=", 1)[-1])
        split = data.get("split") or ("val" if "/images/val/" in path else "train")
        fname = data.get("file_name") or os.path.basename(path)
        stem = os.path.splitext(fname)[0]
        src_img = os.path.join(src, "images", split, fname)
        if not os.path.exists(src_img):
            skipped.append(fname)
            continue
        shutil.copy(src_img, os.path.join(dst, "images", split, fname))
        ann = pick_annotation(task)
        W = H = None
        lines = []
        for r in (ann or {}).get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            W, H = r["original_width"], r["original_height"]
            v = r["value"]
            label = v["rectanglelabels"][0]
            if label not in cid:
                unknown[label] += 1
                continue
            x0 = max(0.0, v["x"] / 100 * W)
            y0 = max(0.0, v["y"] / 100 * H)
            x1 = min(W, (v["x"] + v["width"]) / 100 * W)
            y1 = min(H, (v["y"] + v["height"]) / 100 * H)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            c = cid[label]
            lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            attrs = {"tag": r["meta"]["text"][0]} if r.get("meta", {}).get("text") else {}
            coco[split]["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": c + 1,
                "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                "area": round((x1 - x0) * (y1 - y0), 1), "iscrowd": 0, "attributes": attrs})
            ann_id += 1
            counts[label] += 1
        if W is None:
            from PIL import Image
            W, H = Image.open(src_img).size
        coco[split]["images"].append({"id": img_id, "file_name": fname, "width": W, "height": H,
                                      "source_pdf": data.get("source_pdf", ""),
                                      "page": data.get("page", "")})
        with open(os.path.join(dst, "labels", split, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    for s in ("train", "val"):
        json.dump(coco[s], open(os.path.join(dst, f"annotations_{s}_coco.json"), "w"))

    print(f"images: {len(coco['train']['images'])} train, {len(coco['val']['images'])} val")
    print(f"boxes: {sum(counts.values())}")
    if unknown:
        print("WARNING - labels not in classes.txt were skipped:", dict(unknown))
        print("  Add new classes to the END of classes.txt and data.yaml, then run again.")
    if skipped:
        print(f"WARNING - {len(skipped)} tasks had no matching image in {src}: {skipped[:5]}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
