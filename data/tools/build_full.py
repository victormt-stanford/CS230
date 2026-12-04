"""Build the full schematic-symbol dataset (YOLO + COCO) from the Section E drawings.

Symbol boxes come from the drawing geometry (vector strokes), and each symbol's
class comes from how it is drawn: identical EPLAN shapes were grouped and each
group was named by looking at it (labels_review.py). Device tags are NOT used to
decide a symbol's class, except for devices drawn as a plain rectangle
(power supply, drive, HMI...), where the rectangle itself carries no type.
Cable boxes cover only the colour code text (class = cable_<CODE>).
"""
import json, os, pickle, random, re, shutil, subprocess, collections
from multiprocessing import Pool
import pdfplumber
from PIL import Image, ImageDraw, ImageFont
from geom import gap, union, drawing_area, inside, COLOR_CODES

OUT = "PHMI_full_dataset"
DPI = 200
K = DPI / 72.0
exec(open("labels_review.py").read())          # defines L: shape index -> label
G = pickle.load(open("groups.pkl", "rb"))
SHAPE_LABEL = {G["order"][i]: v for i, v in L.items()}
D = pickle.load(open("cands.pkl", "rb"))
FILES = D["files"]

SYMBOL_CLASSES = [
    "circuit_breaker", "fuse", "contact_no", "contact_nc", "contact_changeover", "relay_coil",
    "safety_relay", "overload_relay", "motor_protector", "transformer", "inductor", "motor", "fan",
    "light", "pushbutton", "emergency_stop", "selector_switch", "limit_switch", "switch",
    "solenoid", "surge_suppressor", "power_supply", "drive", "plc_module", "hmi",
    "control_module", "power_receptacle", "ethernet_receptacle", "terminal_block", "ground",
]
CABLE_CODES = ["BK", "BN", "RD", "OG", "YE", "GN", "BU", "VT", "GY", "WH", "PK", "GD", "TQ",
               "SR", "GNYE", "BKOG", "BUOG", "WHRD", "WHOG", "WHBU", "WHGN"]
CLASSES = SYMBOL_CLASSES + [f"cable_{c}" for c in CABLE_CODES]
CID = {c: i for i, c in enumerate(CLASSES)}
ACTUATED = {"pushbutton", "selector_switch", "emergency_stop"}
CONTACTS = {"contact_no", "contact_nc", "contact_changeover", "pushbutton"}
VAL_FAMILIES_SEED = 7


def family(path):
    return os.path.basename(path)[:7]


def grow(box, page_lines, margin=6.0):
    """Add strokes touching the box that stay within `margin` of it (e.g. a ground's
    long top bar, a coil's sides). Wires run far beyond the margin and are skipped."""
    lim = (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    changed = True
    while changed:
        changed = False
        for l in page_lines:
            b = (l["x0"], l["top"], l["x1"], l["bottom"])
            if gap(b, box) <= 0.8 and inside(b, lim) and not inside(b, box):
                box = union(box, b)
                changed = True
    return box


def min_size(box, m=3.0):
    """Thin symbols (e.g. a coil drawn as a row of bumps) get at least m pt per side."""
    x0, y0, x1, y1 = box
    if x1 - x0 < m:
        c = (x0 + x1) / 2; x0, x1 = c - m / 2, c + m / 2
    if y1 - y0 < m:
        c = (y0 + y1) / 2; y0, y1 = c - m / 2, c + m / 2
    return (x0, y0, x1, y1)


def assemble(cands):
    """Turn labelled shape components into one box per symbol."""
    syms, parts = [], []
    for c in cands:
        lab = SHAPE_LABEL.get(c["sig"], "x")
        if lab in ("x", "?"):
            continue
        if lab.startswith("part:"):
            parts.append([lab[5:], c["box"]])
        else:
            syms.append([lab, c["box"]])
    for cls, box in parts:
        if cls in ACTUATED:
            pool = [s for s in syms if s[0] in CONTACTS]
            lim = 12
        else:
            pool = [s for s in syms if s[0] == cls]
            lim = 8
        near = min(pool, key=lambda s: gap(s[1], box), default=None)
        if near is not None and gap(near[1], box) <= lim:
            near[0] = cls
            near[1] = union(near[1], box)
        else:
            syms.append([cls, box])
    # merge touching pieces of the same multi-part symbol (transformer windings, etc.)
    merged = True
    while merged:
        merged = False
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                a, b = syms[i], syms[j]
                lim = 15 if a[0] == "transformer" else 6
                if a[0] == b[0] and a[0] in ("transformer", "motor", "overload_relay", "solenoid") \
                        and gap(a[1], b[1]) <= lim:
                    a[1] = union(a[1], b[1])
                    del syms[j]
                    merged = True
                    break
            if merged:
                break
    return syms


def cable_boxes(page):
    ws = [w for w in page.extract_words() if inside((w["x0"], w["top"], w["x1"], w["bottom"]),
                                                     drawing_area(page))]
    sizes = [w for w in ws if w["text"].endswith("mm²")]
    out = []
    for w in ws:
        if w["text"] in COLOR_CODES and w["text"] in CABLE_CODES:
            # a cable label: colour code just below a "<n> mm²" size label
            if any(0 < w["top"] - s["top"] <= 12 and abs(w["x0"] - s["x0"]) <= 18 for s in sizes):
                out.append((f"cable_{w['text']}", w["text"],
                            (w["x0"] - 1, w["top"] - 1, w["x1"] + 1, w["bottom"] + 1)))
    return out


def build_page(key):
    fi, pi = key
    d = D["pages"][key]
    page = pdfplumber.open(FILES[fi]).pages[pi]
    lines = [l for l in page.lines if not (l.get("dash") and l["dash"][0])]
    objs = []
    for cls, box in assemble(d["cands"]):
        objs.append((cls, "", min_size(grow(box, lines))))
    for cls, tag, r in d.get("boxdev", []):
        objs.append((cls, tag, r))
    for cls, code, b in cable_boxes(page):
        objs.append((cls, code, b))
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                  os.path.basename(FILES[fi]).replace(" (section E).pdf", "")) + f"_p{pi + 1:02d}"
    return key, name, objs


# Source PDFs that contained hand-drawn coloured markup are rendered from a cleaned copy
CLEANED = {"ECS-5105-DD-CC-BB-AA-TT_RevD(2026-03-23) (section E).pdf": "clean/ECS-5105.pdf"}


def render(job):
    fi, pi, out = job
    src = CLEANED.get(os.path.basename(FILES[fi]), FILES[fi])
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", "-f", str(pi + 1),
                    "-l", str(pi + 1), src, out[:-4]], check=True)


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    keys = sorted(D["pages"])
    with Pool(os.cpu_count()) as pool:
        results = pool.map(build_page, keys, chunksize=4)

    fams = sorted({family(f) for f in FILES})
    random.Random(VAL_FAMILIES_SEED).shuffle(fams)
    val_fams, n = set(), 0
    total_pages = len(keys)
    for f in fams:  # take whole families until ~15% of pages are validation
        if n >= 0.15 * total_pages:
            break
        fp = sum(1 for (fi, _p) in keys if family(FILES[fi]) == f)
        val_fams.add(f)
        n += fp

    for s in ("train", "val"):
        for d in ("images", "labels"):
            os.makedirs(f"{OUT}/{d}/{s}")
    os.makedirs(f"{OUT}/preview")
    coco = {s: {"images": [], "annotations": [],
                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
            for s in ("train", "val")}
    stats = collections.Counter()
    split_stats = {"train": collections.Counter(), "val": collections.Counter()}
    jobs, ann_id, meta = [], 1, []
    for img_id, ((fi, pi), name, objs) in enumerate(results, start=1):
        split = "val" if family(FILES[fi]) in val_fams else "train"
        png = f"{OUT}/images/{split}/{name}.png"
        jobs.append((fi, pi, png))
        meta.append((img_id, fi, pi, name, objs, split, png))
    with Pool(os.cpu_count()) as pool:
        pool.map(render, jobs, chunksize=4)

    font = ImageFont.load_default()
    for img_id, fi, pi, name, objs, split, png in meta:
        W, H = Image.open(png).size
        coco[split]["images"].append({"id": img_id, "file_name": f"{name}.png", "width": W,
                                      "height": H, "source_pdf": os.path.basename(FILES[fi]),
                                      "page": pi + 1})
        lines = []
        for cls, tag, (x0, y0, x1, y1) in objs:
            x0, y0, x1, y1 = max(0, x0 * K), max(0, y0 * K), min(W, x1 * K), min(H, y1 * K)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append(f"{CID[cls]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            attrs = {"tag": tag} if tag else {}
            if cls == "power_supply" or cls in ("drive", "hmi", "plc_module", "control_module", "safety_relay"):
                attrs["class_source"] = "tag suffix (plain rectangle symbol)"
            coco[split]["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": CID[cls] + 1,
                "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                "area": round((x1 - x0) * (y1 - y0), 1), "iscrowd": 0, "attributes": attrs})
            ann_id += 1
            stats[cls] += 1
            split_stats[split][cls] += 1
        with open(f"{OUT}/labels/{split}/{name}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    for split in ("train", "val"):
        with open(f"{OUT}/annotations_{split}_coco.json", "w") as f:
            json.dump(coco[split], f)
    with open(f"{OUT}/data.yaml", "w") as f:
        f.write("path: .\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(CLASSES)}\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    with open(f"{OUT}/classes.txt", "w") as f:
        f.write("\n".join(CLASSES) + "\n")
    json.dump({"val_families": sorted(val_fams),
               "train_images": len(coco["train"]["images"]), "val_images": len(coco["val"]["images"]),
               "boxes_per_class": dict(stats),
               "boxes_per_class_train": dict(split_stats["train"]),
               "boxes_per_class_val": dict(split_stats["val"])},
              open(f"{OUT}/stats.json", "w"), indent=1)
    print("images", len(meta), "train", len(coco["train"]["images"]), "val", len(coco["val"]["images"]))
    print("boxes", sum(stats.values()))
    for c in CLASSES:
        if stats[c]:
            print(f"  {c:<22}{stats[c]:>6}   (val {split_stats['val'][c]})")
    print("classes with no boxes:", [c for c in CLASSES if not stats[c]])


if __name__ == "__main__":
    main()
