"""Section 1: read the text on a print page, with positions, and clean it up.

Output: a list of TextItem (text + box in PNG pixels) and the typed labels we
care about around a breaker: device tag, rating, wire size, colour, wire number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

COLORS = {"BK", "BN", "RD", "OG", "YE", "GN", "BU", "VT", "GY", "WH", "PK",
          "GNYE", "WHRD", "WHBU", "WHOG", "BKOG"}


@dataclass
class TextItem:
    text: str
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 in PNG pixels
    conf: float = 1.0
    source: str = "pdf"                       # "pdf" or "ocr"


# ---------------------------------------------------------------- 1a. read

def read_pdf_text(pdf_path, page_index: int, png_size: tuple[int, int]) -> list[TextItem]:
    """Preferred: EPLAN PDFs carry the exact text. Boxes are scaled to the PNG."""
    import pymupdf
    page = pymupdf.open(pdf_path)[page_index]
    sx, sy = png_size[0] / page.rect.width, png_size[1] / page.rect.height
    items = []
    for x0, y0, x1, y1, word, *_ in page.get_text("words"):
        items.append(TextItem(word, (x0 * sx, y0 * sy, x1 * sx, y1 * sy)))
    return items


def read_ocr_text(png_path, min_conf: float = 0.3, scale: float = 2.0) -> list[TextItem]:
    """Fallback when there is no PDF. Run it on the CLEAN page render, never on
    the image with prediction boxes drawn on it (the overlay text gets read too).
    scale=2 upsamples the page first: at 2197 px wide, small labels such as
    "6 mm²" are missed at 1x and read correctly at 2x. Boxes are returned in
    the original pixel space."""
    import cv2
    import easyocr
    img = cv2.imread(str(png_path))
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    reader = easyocr.Reader(["en"], verbose=False)              # uses CUDA/MPS automatically if present
    items = []
    for pts, text, conf in reader.readtext(img):
        if conf >= min_conf:
            xs, ys = [p[0] / scale for p in pts], [p[1] / scale for p in pts]
            items.append(TextItem(text, (min(xs), min(ys), max(xs), max(ys)), float(conf), "ocr"))
    return items


# ---------------------------------------------------------------- 1b. clean OCR

_DIGIT_FIX = str.maketrans({"l": "1", "I": "1", "L": "1", "|": "1", "S": "5", "O": "0", "o": "0", "B": "8", "Z": "2"})
_OVERLAY = re.compile(r"^(?:[A-Za-z_]+\s+)?\d[.,]\d{2}$")    # "BK 1,00", "0.99": detector score text


# Letter pairs OCR confuses on this drawing font (E read for B, etc.)
_CONFUSABLE = {("E", "B"), ("8", "B"), ("R", "B"), ("0", "O"), ("U", "V"), ("C", "G")}


# Real words/abbreviations on prints that are one letter away from a colour code
_WORDS = {"OR", "PE", "TO", "ON", "OF", "IN", "AT", "NO", "IS", "BY", "BE", "AS", "OK", "MCP", "AVT", "BAR"}


def _one_edit(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def _confusable(a: str, b: str) -> bool:
    return any((x, y) in _CONFUSABLE for x, y in zip(a, b) if x != y)


def clean_ocr(item: TextItem) -> TextItem | None:
    t = item.text.strip()
    if _OVERLAY.match(t) or t.lower() in {"breaker", "circuit_breaker"}:
        return None                                            # drawn by our own overlay
    t = re.sub(r"mm\s*[?²2\^]+", "mm²", t)                      # "16 mm?" -> "16 mm²"
    # Device tag: E + 3 digits + letters. OCR swaps 1/l, 5/S inside the digits.
    m = re.match(r"^([A-Z])([0-9lILSOoBZ]{3})([A-Z]{1,5}\d*)$", t)
    if m:
        t = m.group(1) + m.group(2).translate(_DIGIT_FIX) + m.group(3)
    # Colour code one letter off a valid code ("EK" -> "BK"), only when unambiguous.
    if re.fullmatch(r"[A-Z]{2,4}", t) and t not in COLORS and t not in _WORDS:
        near = [c for c in COLORS if _one_edit(t, c)]
        if len(near) > 1:                                      # "EK": BK or PK? prefer a known OCR confusion
            near = [c for c in near if _confusable(t, c)]
        if len(near) == 1:
            t = near[0]
    return TextItem(t, item.box, item.conf, item.source)


# ---------------------------------------------------------------- 1c. parse

TAG_RE = re.compile(r"^E(\d{3})([A-Z]{1,5})\d*$")              # E152CB -> line 152, kind CB
SIZE_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*mm²$")
AWG_RE = re.compile(r"^#?(\d{1,2})\s*AWG$", re.I)
RATING_RE = re.compile(r"^((?:\d+(?:\.\d+)?\s*(?:OR|/|,)\s*)*\d+(?:\.\d+)?)\s*(?:A|AMP|AMPS)$", re.I)
WIRENO_RE = re.compile(r"^(\d{3})(\d)(L[123]|N|PE)?$")          # 1521L1 -> line 152, index 1, phase L1


def parse(item: TextItem) -> dict | None:
    """Return {"kind": ..., ...} for labels we use, else None."""
    t = item.text
    if m := TAG_RE.match(t):
        return {"kind": "tag", "tag": t, "line": int(m.group(1)), "suffix": m.group(2)}
    if m := SIZE_RE.match(t):
        return {"kind": "size", "mm2": float(m.group(1).replace(",", "."))}
    if m := AWG_RE.match(t):
        return {"kind": "size", "awg": int(m.group(1))}
    if m := RATING_RE.match(t):
        # "15 OR 30 AMP" is one breaker offered in two package variants -> keep both
        return {"kind": "rating", "amps": [float(v) for v in re.findall(r"\d+(?:\.\d+)?", m.group(1))]}
    if t in COLORS:
        return {"kind": "color", "color": t}
    if m := WIRENO_RE.match(t):
        return {"kind": "wire_number", "wire": t, "line": int(m.group(1)), "phase": m.group(3)}
    return None


def _merge_number_unit(items: list[TextItem]) -> list[TextItem]:
    """OCR often splits "6 mm²" into "6" and "mm²". Re-join a bare number that
    sits just left of a bare unit on the same text row."""
    units = [i for i in items if i.text in ("mm²", "AMP", "A")]
    nums = [i for i in items if re.fullmatch(r"\d+(?:[.,]\d+)?", i.text)]
    used = set()
    for u in units:
        h = u.box[3] - u.box[1]
        for n in nums:
            same_row = abs((n.box[1] + n.box[3]) / 2 - (u.box[1] + u.box[3]) / 2) < 0.6 * h
            gap = u.box[0] - n.box[2]
            if same_row and -2 <= gap <= 1.5 * h and id(n) not in used:
                used.add(id(n))
                u.text = f"{n.text} {u.text}"
                u.box = (n.box[0], min(n.box[1], u.box[1]), u.box[2], max(n.box[3], u.box[3]))
                break
    return [i for i in items if id(i) not in used]


def load_page_labels(items: list[TextItem]) -> list[tuple[TextItem, dict]]:
    cleaned = []
    for it in items:
        if it.source == "ocr":
            it = clean_ocr(it)
            if it is None:
                continue
        cleaned.append(it)
    out = []
    for it in _merge_number_unit(cleaned):
        p = parse(it)
        if p:
            out.append((it, p))
    return out
