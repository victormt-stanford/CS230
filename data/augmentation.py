import json, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
COCO_IN  = HERE / "annotations_train_coco.json"
IMG_DIR  = HERE / "images" / "train"           # only training images are used/augmented
COCO_OUT = HERE / "annotations_train_coco_aug.json"  # original + augmented

TARGET = None          # None = median boxes per class; or set a number, e.g. 150
PASTES_PER_PAGE = 8    # symbols pasted onto each new page
MAX_NEW_PAGES = 300
PAD = 4                # pixels of margin around each cut-out symbol
SCALE = (0.9, 1.1)     # slight size variation
SEED = 42
random.seed(SEED)

coco = json.load(open(COCO_IN, encoding="utf-8"))
names = {c["id"]: c["name"] for c in coco["categories"]}
train_imgs = [im for im in coco["images"] if (IMG_DIR / im["file_name"]).exists()]
train_ids = {im["id"] for im in train_imgs}
img_by_id = {im["id"]: im for im in train_imgs}
train_anns = [a for a in coco["annotations"] if a["image_id"] in train_ids]
anns_by_img = defaultdict(list)
for a in train_anns:
    anns_by_img[a["image_id"]].append(a)

counts = Counter(a["category_id"] for a in train_anns)
target = TARGET or int(np.median([counts.get(c, 0) for c in names]))
deficit = {c: target - counts[c] for c in names if 0 < counts[c] < target}
missing = [names[c] for c in names if counts.get(c, 0) == 0]

print(f"{len(train_imgs)} train images, target {target} boxes per class")
if missing:
    print("No training examples (can't augment, need real data):", missing)

# Cut out every example of the classes below target
crops = defaultdict(list)
cache = {}
for a in train_anns:
    cid = a["category_id"]
    if cid not in deficit:
        continue
    fn = img_by_id[a["image_id"]]["file_name"]
    if fn not in cache:
        cache[fn] = Image.open(IMG_DIR / fn).convert("RGB")
    src = cache[fn]
    x, y, w, h = a["bbox"]
    box = (max(0, int(x) - PAD), max(0, int(y) - PAD),
           min(src.width, int(x + w) + PAD), min(src.height, int(y + h) + PAD))
    crops[cid].append((src.crop(box), (x - box[0], y - box[1], w, h)))
cache.clear()

def overlaps(r, rects):
    x, y, w, h = r
    return any(x < rx + rw and rx < x + w and y < ry + rh and ry < y + h
               for rx, ry, rw, rh in rects)

next_img_id = max(im["id"] for im in coco["images"]) + 1
next_ann_id = max(a["id"] for a in coco["annotations"]) + 1
new_images, new_anns = [], []

for page in range(MAX_NEW_PAGES):
    needy = [c for c, v in deficit.items() if v > 0]
    if not needy:
        break
    meta = random.choice(train_imgs)
    base = Image.open(IMG_DIR / meta["file_name"]).convert("RGB")
    gray = np.array(base.convert("L"))
    occupied = [tuple(a["bbox"]) for a in anns_by_img[meta["id"]]]
    pasted = []

    for _ in range(PASTES_PER_PAGE):
        needy = [c for c, v in deficit.items() if v > 0]
        if not needy:
            break
        cid = random.choices(needy, weights=[deficit[c] for c in needy])[0]
        crop, (rx, ry, rw, rh) = random.choice(crops[cid])
        s = random.uniform(*SCALE)
        crop_s = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))),
                             Image.LANCZOS)
        cw, ch = crop_s.size
        if cw >= base.width or ch >= base.height:
            continue
        for _try in range(60):
            px = random.randint(0, base.width - cw)
            py = random.randint(0, base.height - ch)
            region = gray[py:py + ch, px:px + cw]
            if region.mean() < 245 or (region < 200).mean() > 0.005:
                continue  # not a blank area
            if overlaps((px - PAD, py - PAD, cw + 2 * PAD, ch + 2 * PAD), occupied):
                continue
            base.paste(crop_s, (px, py))
            gray[py:py + ch, px:px + cw] = np.array(crop_s.convert("L"))
            occupied.append((px, py, cw, ch))
            pasted.append((cid, [px + rx * s, py + ry * s, rw * s, rh * s]))
            deficit[cid] -= 1
            break

    if not pasted:
        continue
    fname = f"{Path(meta['file_name']).stem}__aug{page:04d}.png"
    base.save(IMG_DIR / fname)
    new_images.append({**{k: v for k, v in meta.items() if k not in ("id", "file_name")},
                       "id": next_img_id, "file_name": fname, "augmented": True})
    # keep the base page's original boxes + add the pasted ones
    all_boxes = [(a["category_id"], a["bbox"]) for a in anns_by_img[meta["id"]]] + pasted
    for cid, bbox in all_boxes:
        bbox = [round(v, 2) for v in bbox]
        new_anns.append({"id": next_ann_id, "image_id": next_img_id, "category_id": cid,
                         "bbox": bbox, "area": round(bbox[2] * bbox[3], 2), "iscrowd": 0})
        next_ann_id += 1
    next_img_id += 1

out = {**coco, "images": coco["images"] + new_images,
       "annotations": coco["annotations"] + new_anns}
json.dump(out, open(COCO_OUT, "w", encoding="utf-8"), indent=2)

after = Counter(a["category_id"] for a in train_anns) + Counter(a["category_id"] for a in new_anns)
print(f"\nCreated {len(new_images)} augmented pages -> {COCO_OUT.name}")
print(f"{'class':40} {'before':>7} {'after':>7}")
for cid in sorted(names, key=lambda c: counts.get(c, 0)):
    print(f"{names[cid][:40]:40} {counts.get(cid, 0):7} {after.get(cid, 0):7}")