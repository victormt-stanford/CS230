"""Create Label Studio files from the PHMI dataset (YOLO labels).

Writes, next to the dataset folder's contents:
    label_studio/label_config.xml   paste into Project > Settings > Labeling Interface
    label_studio/tasks.json         import into the project (boxes come in as annotations)

Images are referenced through Label Studio "local files" serving, relative to
LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT, which must be the folder that CONTAINS
the dataset folder. See LABEL_STUDIO_README.md.

Usage:
    python make_label_studio.py PHMI_full_dataset
"""
import colorsys, glob, json, os, sys, urllib.parse
from PIL import Image


def color(i, name):
    if name.startswith("cable_"):
        return "#E600C8"
    if name == "circuit_breaker":
        return "#E00000"
    if name == "transformer":
        return "#1414B4"
    r, g, b = colorsys.hsv_to_rgb((i * 0.137) % 1, 0.85, 0.8)
    return "#%02X%02X%02X" % (int(r * 255), int(g * 255), int(b * 255))


def main(root):
    root = os.path.abspath(root)
    ds = os.path.basename(root)
    names = [l.strip() for l in open(os.path.join(root, "classes.txt")) if l.strip()]
    out = os.path.join(root, "label_studio")
    os.makedirs(out, exist_ok=True)

    # optional per-box attributes (device tag) from the COCO files
    tags = {}
    for path in glob.glob(os.path.join(root, "annotations_*_coco.json")):
        coco = json.load(open(path))
        files = {im["id"]: im for im in coco["images"]}
        for a in coco["annotations"]:
            im = files[a["image_id"]]
            x, y, w, h = a["bbox"]
            key = (im["file_name"], round(x), round(y), round(w), round(h))
            tags[key] = a.get("attributes", {})
        for im in coco["images"]:
            tags[("__meta__", im["file_name"])] = {"source_pdf": im.get("source_pdf", ""),
                                                   "page": im.get("page", "")}

    labels = "\n".join(f'    <Label value="{n}" background="{color(i, n)}"/>'
                       for i, n in enumerate(names))
    config = f"""<View>
  <Header value="$source_pdf  -  page $page  ($split)"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.15">
{labels}
  </RectangleLabels>
</View>
"""
    open(os.path.join(out, "label_config.xml"), "w").write(config)

    tasks, n_boxes = [], 0
    for split in ("train", "val"):
        for img in sorted(glob.glob(os.path.join(root, "images", split, "*.png"))):
            fname = os.path.basename(img)
            stem = os.path.splitext(fname)[0]
            W, H = Image.open(img).size
            rel = f"{ds}/images/{split}/{fname}"
            result = []
            lbl = os.path.join(root, "labels", split, stem + ".txt")
            for k, line in enumerate(open(lbl) if os.path.exists(lbl) else []):
                if not line.strip():
                    continue
                c, cx, cy, w, h = line.split()
                c, cx, cy, w, h = int(c), float(cx), float(cy), float(w), float(h)
                x0, y0 = (cx - w / 2) * W, (cy - h / 2) * H
                item = {
                    "id": f"{stem[-20:]}_{k}", "type": "rectanglelabels",
                    "from_name": "label", "to_name": "image",
                    "original_width": W, "original_height": H, "image_rotation": 0,
                    "value": {"x": (cx - w / 2) * 100, "y": (cy - h / 2) * 100,
                              "width": w * 100, "height": h * 100, "rotation": 0,
                              "rectanglelabels": [names[c]]},
                }
                attrs = tags.get((fname, round(x0), round(y0), round(w * W), round(h * H)), {})
                if attrs.get("tag"):
                    item["meta"] = {"text": [attrs["tag"]]}
                result.append(item)
            n_boxes += len(result)
            meta = tags.get(("__meta__", fname), {})
            tasks.append({
                "data": {"image": "/data/local-files/?d=" + urllib.parse.quote(rel),
                         "split": split, "file_name": fname,
                         "source_pdf": meta.get("source_pdf", ""), "page": meta.get("page", "")},
                "annotations": [{"result": result, "ground_truth": False}],
            })
    json.dump(tasks, open(os.path.join(out, "tasks.json"), "w"))
    print(f"{len(tasks)} tasks, {n_boxes} boxes, {len(names)} classes -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
