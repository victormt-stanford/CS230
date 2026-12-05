"""Section 2: follow the drawn conductors out of each breaker and find what they reach.

Inputs (from the earlier sections):
    png        the page image you ran Prediction.ipynb on (same pixel space as the boxes)
    dets       list[Detection]  from section 1b (load_detections_json)
    text_items list[TextItem]   from section 1 (all text, used to erase text before tracing)

Output, per breaker: a list of Conductor objects, one per terminal wire:
    side        "line" (terminals 1/3/5: left, or top for vertical devices like E104DISC)
                or "load" (terminals 2/4/6: right, or bottom)
    edge        which box edge it leaves from: left / right / top / bottom
    start, end  (x, y) where the conductor leaves the box and where it stops
    style       "solid" or "dashed" (dashed = field wiring outside the panel)
    end_kind    what is at the far end: "bus", "device", "reference", "open"
    end_detail  e.g. the vertical bus x, the device id/label, or the reference text
    crossings   vertical lines that touch/cross this conductor (used in section 3
                to find the tick mark that ties a size label to its conductors)

Idea: a schematic is mostly horizontal and vertical strokes. We keep only
long straight strokes (morphological opening), so text and symbols drop out,
then walk along a conductor pixel by pixel until it stops.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from section1_page_text import TextItem
from SavePrediction import Detection


@dataclass
class Conductor:
    breaker_id: str
    side: str                       # "line" or "load"
    edge: str                       # "left" | "right" | "top" | "bottom"
    start: tuple[int, int]          # (x, y) at the box edge
    end: tuple[int, int]            # (x, y) where the conductor stops
    style: str                      # "solid" | "dashed"
    end_kind: str = "open"          # "bus" | "device" | "reference" | "field_box" | "open"
    end_detail: str = ""
    crossings: list[tuple[int, int, int]] = field(default_factory=list)
    # crossings: perpendicular strokes touching the conductor, as (position along
    # the conductor, from, to). Horizontal conductor: (x, y_top, y_bottom).
    # Vertical conductor: (y, x_left, x_right).


# ---------------------------------------------------------------- 2a. masks

def ink_mask(png_path) -> np.ndarray:
    """1 where the drawing has dark, grey/black ink. Coloured overlay boxes from
    draw_bounding_boxes are ignored, so _pred.png images work too."""
    rgb = cv2.imread(str(png_path))[:, :, ::-1].astype(int)
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    return ((mx < 130) & (mx - mn < 50)).astype(np.uint8)


def line_masks(ink: np.ndarray, text_items: list[TextItem], min_len: int = 25) -> dict[str, np.ndarray]:
    """Split the ink into solid/dashed horizontal and vertical strokes.
    min_len: shortest stroke counted as a line (px). 25 px suits a 2197-px-wide
    page; scale it if you predict at another resolution."""
    # Solid lines: text is NOT erased. Letter strokes are shorter than min_len so
    # the opening removes them, and erasing OCR boxes would cut conductors that
    # run right next to vertical wire numbers (E104DISC's 1041L1-L3).
    # Dashed lines: text IS erased, because closing the gaps would otherwise
    # glue the letters of "15 OR 30 AMP" into a fake dashed line.
    no_text = ink.copy()
    for t in text_items:
        x0, y0, x1, y1 = (int(v) for v in t.box)
        no_text[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 0
    k = lambda w, h: cv2.getStructuringElement(cv2.MORPH_RECT, (w, h))
    m = {}
    for name, long_k, longer_k, gap_k in (("h", k(min_len, 1), k(2 * min_len, 1), k(15, 1)),
                                          ("v", k(1, min_len), k(1, 2 * min_len), k(1, 15))):
        solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, long_k)
        # dashed: close the gaps between dashes first, then keep what became long
        closed = cv2.morphologyEx(no_text, cv2.MORPH_CLOSE, gap_k)
        dashed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, longer_k) & (1 - solid)
        m[name + "_solid"], m[name + "_dashed"] = solid, dashed
    return m


# ---------------------------------------------------------------- 2b. terminals

def _groups(idx: np.ndarray, gap: int = 2) -> list[int]:
    """Collapse consecutive pixel rows (a line is 1-3 px thick) to one centre value."""
    if len(idx) == 0:
        return []
    parts = np.split(idx, np.where(np.diff(idx) > gap)[0] + 1)
    return [int(np.mean(p)) for p in parts]


def terminal_rows(box, along: np.ndarray, pad: int = 10) -> dict[str, list[int]]:
    """Rows where a conductor touches the left or right edge of the box.
    `along` is a mask of strokes running left-right. The box is searched
    `pad` px beyond its top/bottom too: the detector box often clips the
    top terminal by a few pixels (E158CB, E170CB)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    ya = max(0, y0 - pad)
    return {"near": [ya + r for r in _groups(np.where(along[ya:y1 + pad, max(0, x0 - pad):x0 + 3].any(axis=1))[0])],
            "far": [ya + r for r in _groups(np.where(along[ya:y1 + pad, x1 - 3:x1 + pad].any(axis=1))[0])]}


# ---------------------------------------------------------------- 2c. walk

def follow(along: np.ndarray, y: int, x: int, step: int, max_gap: int = 12) -> tuple[int, int]:
    """Walk along row y (re-centring by ±1 px) from x, direction step (-1 / +1).
    Stops after max_gap px without ink; 12 px bridges the gaps in dashed lines."""
    w = along.shape[1]
    gap, last = 0, (x, y)
    while 0 <= x < w and gap <= max_gap:
        col = along[max(0, y - 1):y + 2, x]
        if col.any():
            if not col[min(1, y)]:
                y = max(0, y - 1) + int(np.argmax(col))
            last, gap = (x, y), 0
        else:
            gap += 1
        x += step
    return last


def _crossings(y: int, xa: int, xb: int, across: np.ndarray) -> list[tuple[int, int, int]]:
    """Perpendicular strokes touching row y between xa and xb: (x, from, to)."""
    xs = np.where(across[max(0, y - 2):y + 3, xa:xb + 1].any(axis=0))[0]
    out = []
    for x in _groups(xs):
        x += xa
        col = across[:, x]
        top = bot = y
        while top > 0 and col[top - 1]:
            top -= 1
        while bot < len(col) - 1 and col[bot + 1]:
            bot += 1
        out.append((x, top, bot))
    return out


def _end_kind(x: int, y: int, across_solid, across_dashed, boxes, texts, reach: int = 16):
    """What sits at the end point (x, y)? Checked in this order:
    another detected device -> vertical bus -> dashed field box -> reference text."""
    for did, label, (bx0, by0, bx1, by1) in boxes:
        if bx0 - reach <= x <= bx1 + reach and by0 - 4 <= y <= by1 + 4:
            return "device", f"{did} {label}"
    y0, x0 = max(0, y - reach), max(0, x - reach)
    if across_solid[y0:y + reach, x0:x + reach].any():     # EPLAN draws a small diagonal before the bus
        cols = np.where(across_solid[y0:y + reach, x0:x + reach].any(axis=0))[0]
        return "bus", f"at {x0 + int(cols[np.argmin(np.abs(x0 + cols - x))])}"
    if across_dashed[y0:y + reach, x0:x + reach].any():
        return "field_box", "dashed outline: device outside the panel"
    for text, (tx0, ty0, tx1, ty1) in texts:
        if tx0 - reach <= x <= tx1 + reach and ty0 - 6 <= y <= ty1 + 6:
            return "reference", text
    return "open", ""


def _trace(me_box, me_id, along_s, along_d, across_s, across_d, boxes, texts, edges):
    """Trace in one orientation. All arrays/boxes are in that orientation's
    frame (x = along the conductor). `edges` names the near/far box edges."""
    along = along_s | along_d
    x0, _, x1, _ = (int(v) for v in me_box)
    out = []
    for which, rows in terminal_rows(me_box, along).items():
        step, xs = (-1, x0 - 2) if which == "near" else (1, x1 + 2)
        for y in rows:
            xe, ye = follow(along, y, xs, step)
            xa, xb = sorted((xs, xe))
            if xb - xa < 20:                                    # a stroke of the symbol itself, not a wire
                continue
            solid = along_s[max(0, y - 1):y + 2, xa:xb + 1].any(axis=0).mean() > 0.8
            kind, detail = _end_kind(xe, ye, across_s, across_d, boxes, texts)
            out.append(dict(edge=edges[which], start=(xs, y), end=(xe, ye),
                            style="solid" if solid else "dashed", end_kind=kind, end_detail=detail,
                            crossings=_crossings(y, xa, xb, across_s)))
    return out


# ---------------------------------------------------------------- 2d. main entry

def trace_breaker(me: Detection, masks: dict, dets: list[Detection], text_items: list[TextItem]) -> list[Conductor]:
    others = [d for d in dets if d.id != me.id]
    boxes = [(d.id, d.label, d.box) for d in others]
    texts = [(t.text, t.box) for t in text_items]
    T = lambda b: (b[1], b[0], b[3], b[2])                      # swap x/y of a box

    found = _trace(me.box, me.id, masks["h_solid"], masks["h_dashed"], masks["v_solid"], masks["v_dashed"],
                   boxes, texts, {"near": "left", "far": "right"})
    # Vertical devices (E104DISC): same code on the transposed image
    vert = _trace(T(me.box), me.id, masks["v_solid"].T, masks["v_dashed"].T, masks["h_solid"].T, masks["h_dashed"].T,
                  [(i, l, T(b)) for i, l, b in boxes], [(t, T(b)) for t, b in texts], {"near": "top", "far": "bottom"})
    for v in vert:                                              # back to page coordinates
        v["start"], v["end"] = v["start"][::-1], v["end"][::-1]
    # A device is drawn either left-right (E152CB) or top-bottom (E104DISC).
    # Keep the orientation with more conductors; the other one is usually a
    # line that just passes through the box.
    if found and vert:
        found, vert = (found, []) if len(found) >= len(vert) else ([], vert)
    out = []
    for c in found + vert:
        side = "line" if c["edge"] in ("left", "top") else "load"
        out.append(Conductor(me.id, side, **c))
    return out


def trace_all_breakers(png_path, dets: list[Detection], text_items: list[TextItem],
                       breaker_labels=("circuit_breaker",)) -> dict[str, list[Conductor]]:
    """Main entry. png_path = the image you predicted on (or its _pred.png)."""
    masks = line_masks(ink_mask(png_path), text_items)
    return {d.id: trace_breaker(d, masks, dets, text_items) for d in dets if d.label in breaker_labels}


# ---------------------------------------------------------------- 2e. picture to check by eye

def draw_conductors(png_path, results: dict[str, list[Conductor]], out_path) -> None:
    """Line side in green, load side in red, end points as circles, ticks in orange."""
    img = cv2.imread(str(png_path))
    for conds in results.values():
        for c in conds:
            color = (0, 170, 0) if c.side == "line" else (0, 0, 220)        # BGR
            cv2.line(img, c.start, c.end, color, 3)
            cv2.circle(img, c.end, 6, color, 2)
            for pos, a, b in c.crossings:
                if c.edge in ("left", "right") and b - a < 120:            # short verticals = label ticks
                    cv2.line(img, (pos, a), (pos, b), (0, 140, 255), 3)
    cv2.imwrite(str(out_path), img)
