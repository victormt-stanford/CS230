"""Section 1b: read the Faster R-CNN boxes and class labels (built on Prediction.ipynb),
and list the text labels around each box.

How it plugs into Prediction.ipynb
----------------------------------
Your notebook already gives us everything:
    names = load_class_names(ANNOTATIONS)        # {category_id: "circuit_breaker", ...}
    img, det = predict(model, path, device)      # det = {"boxes", "labels", "scores"}, already >= SCORE_THR

Add ONE line inside the loop in main(), right after predict():
    save_detections_json(OUT_DIR / f"{path.stem}_det.json", det, names, img.shape)

That writes the boxes next to each *_pred.png. Everything after this section
reads those JSON files, so the NLP side never needs to load the model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

from section1_page_text import TextItem


@dataclass
class Detection:
    id: str
    label: str                                  # class name from the COCO categories, e.g. "circuit_breaker"
    label_id: int                               # category id the model predicted
    score: float
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in PNG pixels (same image you predicted on)


# ---------------------------------------------------------------- 1b-1. from your predict()

def det_to_detections(det: dict, names: dict[int, str]) -> list[Detection]:
    """det = second return value of predict() in Prediction.ipynb (tensors on CPU,
    already filtered by SCORE_THR). names = load_class_names(ANNOTATIONS)."""
    out = []
    for i, (b, l, s) in enumerate(zip(det["boxes"].tolist(), det["labels"].tolist(), det["scores"].tolist())):
        out.append(Detection(f"D{i:03d}", names.get(int(l), str(int(l))), int(l), round(float(s), 3), tuple(b)))
    return out


def save_detections_json(path, det: dict, names: dict[int, str], img_shape) -> None:
    """img_shape = img.shape from predict(): (3, H, W)."""
    _, h, w = img_shape
    dets = det_to_detections(det, names)
    Path(path).write_text(json.dumps({"image_size": [int(w), int(h)],
                                      "detections": [asdict(d) for d in dets]}, indent=1))


def load_detections_json(path) -> list[Detection]:
    data = json.loads(Path(path).read_text())
    return [Detection(d["id"], d["label"], d["label_id"], d["score"], tuple(d["box"])) for d in data["detections"]]


# ---------------------------------------------------------------- 1b-2. test helper (no model needed)

# Same list as CLASSES_COLORS in Prediction.ipynb; draw_bounding_boxes uses
# CLASSES_COLORS[label_id % 52], so a box colour tells us its category id.
CLASSES_COLORS = [
    "red", "blue", "green", "orange", "purple", "brown", "pink", "gray", "olive", "cyan",
    "magenta", "yellow", "navy", "teal", "maroon", "lime", "gold", "coral", "salmon", "orchid",
    "turquoise", "indigo", "crimson", "chocolate", "darkgreen", "darkorange", "deepskyblue", "deeppink",
    "slateblue", "tomato", "khaki", "plum", "sienna", "steelblue", "seagreen", "peru", "tan", "violet",
    "darkviolet", "firebrick", "royalblue", "springgreen", "darkcyan", "goldenrod", "hotpink",
    "lightgreen", "skyblue", "chartreuse", "darkred", "mediumpurple", "yellowgreen", "darkslategray",
]


def boxes_from_pred_png(png_path, names: dict[int, str] | None = None, tol: int = 12,
                        min_side: int = 12) -> list[Detection]:
    """Recover boxes from a *_pred.png when the JSON was not saved.
    Only for testing: thin boxes can merge with text, and two classes that share
    a colour (id and id+52) cannot be told apart. Use the JSON for real runs."""
    import cv2
    import numpy as np
    from PIL import ImageColor
    rgb = cv2.imread(str(png_path))[:, :, ::-1].astype(int)
    dets = []
    for idx, cname in enumerate(CLASSES_COLORS):
        color = np.array(ImageColor.getrgb(cname))
        mask = (np.abs(rgb - color).max(axis=2) <= tol).astype("uint8")
        if mask.sum() < 4 * min_side:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            if w >= min_side and h >= min_side and area < 0.6 * w * h:   # an outline, not a filled blob
                label = names.get(idx, f"class_{idx}") if names else f"class_{idx}"
                dets.append(Detection(f"D{len(dets):03d}", label, idx, 1.0, (x, y, x + w, y + h)))
    return dets


# ---------------------------------------------------------------- 1b-3. text around a box

def labels_around(det: Detection, labels: list[tuple[TextItem, dict]], margin: float) -> list[tuple[TextItem, dict, float]]:
    """Every parsed text label within `margin` px of the box, nearest first.
    This is only the CANDIDATE list; sections 2-5 decide which ones really
    belong to the breaker's conductors."""
    x0, y0, x1, y1 = det.box
    out = []
    for it, p in labels:
        bx0, by0, bx1, by1 = it.box
        dx = max(0.0, max(x0, bx0) - min(x1, bx1))
        dy = max(0.0, max(y0, by0) - min(y1, by1))
        d = (dx * dx + dy * dy) ** 0.5
        if d <= margin:
            out.append((it, p, d))
    return sorted(out, key=lambda t: t[2])
