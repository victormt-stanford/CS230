"""label_model.py - load the trained DistilBERT label model and predict.

This is the ONLY file the prediction notebook needs (plus the model folder
written by train_label_distilbert.py). It does no training.

    from label_model import LabelModel
    labeler = LabelModel("label_model_distilbert")          # once, before the image loop
    labels  = labeler.load_page_labels(items)               # items = OCR/PDF TextItems of one page
    circuits = label_circuits(dets, items, conductors, label_fn=labeler.load_page_labels)

Output: list of (TextItem, dict) where dict is one of
    {"kind": "tag",         "tag": "E152CB", "line": 152, "suffix": "CB"}
    {"kind": "size",        "mm2": 16.0}   or {"kind": "size", "awg": 14}
    {"kind": "rating",      "amps": [15.0, 30.0]}
    {"kind": "color",       "color": "BK"}
    {"kind": "wire_number", "wire": "1041L1", "line": 104, "phase": "L1"}
plus "source": "distilbert 0.97" or "regex fallback".
"""
from __future__ import annotations

import torch
from colorama import Fore, Style 

from section1_page_text import COLORS, TextItem, clean_ocr, parse

LABELS = ["TAG", "SIZE", "RATING", "COLOR", "WIRE"]
MAX_LEN = 48


#Device Selection
def get_device():
    MP=False
    DEVICE = "cpu"
    autocast = False
    if torch.cuda.is_available():
        DEVICE = "cuda"
        print(f"Device Selected: {Fore.GREEN} {DEVICE} {Style.RESET_ALL}")
    elif torch.mps.is_available():
        DEVICE = "mps"
        print(f"Device Selected: {Fore.LIGHTWHITE_EX} {DEVICE} {Style.RESET_ALL}")
    elif torch.xpu.is_available():
        DEVICE = "xpu"
        print(f"Device Selected: {Fore.BLUE} {DEVICE} {Style.RESET_ALL}")
    else:
        print(f"Device Selected: {Fore.RED} {DEVICE} {Style.RESET_ALL}")

    if torch.GradScaler(DEVICE).is_enabled:
        MP=True
        print(f"{Fore.LIGHTBLUE_EX} GradScalar Enabled? {MP} {Style.RESET_ALL}")

    if torch.amp.autocast_mode.is_autocast_available(DEVICE):
        autocast=True
        print(f"{Fore.LIGHTBLUE_EX} Autocast Enabled? {MP} {Style.RESET_ALL}")
                  
    return DEVICE, MP, autocast



# ------------------------------------------------------------ text pieces that belong together

def merge_split_labels(items: list[TextItem]) -> list[TextItem]:
    """OCR often returns "6" and "mm?" as two boxes; join them before predicting."""
    def is_num(t):
        return t.replace(".", "", 1).replace(",", "", 1).isdigit()

    def is_unit(t):
        u = t.upper()
        return u.startswith("MM") or u.startswith("AMP") or u in ("A", "AWG")

    items = [TextItem(i.text.strip(), i.box, i.conf, i.source) for i in items if i.text.strip()]
    used = set()
    for u in items:
        if not is_unit(u.text):
            continue
        h = u.box[3] - u.box[1]
        for n in items:
            if id(n) in used or n is u or not is_num(n.text):
                continue
            same_row = abs((n.box[1] + n.box[3]) / 2 - (u.box[1] + u.box[3]) / 2) < 0.6 * h
            if same_row and -2 <= u.box[0] - n.box[2] <= 1.5 * h:
                used.add(id(n))
                u.text = f"{n.text} {u.text}"
                u.box = (n.box[0], min(n.box[1], u.box[1]), u.box[2], max(n.box[3], u.box[3]))
                break
    return [i for i in items if id(i) not in used]


# ------------------------------------------------------------ span text -> value

_DIGIT = str.maketrans({"l": "1", "I": "1", "L": "1", "|": "1", "S": "5", "O": "0", "o": "0", "D": "0",
                        "B": "8", "Z": "2"})


def _numbers(s: str) -> list[float]:
    out, cur = [], ""
    for c in s + " ":
        if c.isdigit() or (c in ".," and cur):
            cur += "." if c == "," else c
        else:
            if cur.strip("."):
                out.append(float(cur.strip(".")))
            cur = ""
    return out


def _word_numbers(s: str) -> list[float]:
    """'15 0R 30 AMP' -> [15, 30];  '3O AMP' -> [30]."""
    out = []
    for w in s.replace(",", ".").split():
        w = w.translate(_DIGIT)
        if w.replace(".", "", 1).isdigit():
            out.append(float(w))
    return out


def to_value(label: str, span: str) -> dict | None:
    if label == "TAG":
        digits = span[1:4].translate(_DIGIT)
        if len(span) < 5 or not digits.isdigit():
            return None
        return {"kind": "tag", "tag": "E" + digits + span[4:], "line": int(digits),
                "suffix": "".join(c for c in span[4:] if c.isalpha())}
    if label == "SIZE":
        s = span.replace("?", "²").upper()
        nums = _numbers(s.replace("MM2", "MM").replace("MM²", "MM"))
        if not nums:
            return None
        return {"kind": "size", "awg": int(nums[0])} if "AWG" in s else {"kind": "size", "mm2": nums[0]}
    if label == "RATING":
        nums = _word_numbers(span) or _numbers(span)
        return {"kind": "rating", "amps": nums} if nums else None
    if label == "COLOR":
        c = span.upper().replace(" ", "")
        if c not in COLORS:
            fixed = clean_ocr(TextItem(c, (0, 0, 0, 0), 1.0, "ocr"))     # one letter off: EK -> BK
            c = fixed.text if fixed else c
        return {"kind": "color", "color": c} if c in COLORS else None
    if label == "WIRE":
        w = span.replace(" ", "")
        head = w[:4].translate(_DIGIT)
        if not head.isdigit():
            return None
        tail = w[4:5] + w[5:].translate(_DIGIT)                       # "Ll" -> "L1"
        phase = tail if tail in ("L1", "L2", "L3", "N", "PE") else None
        return {"kind": "wire_number", "wire": head + (phase or ""), "line": int(head[:3]), "phase": phase}
    return None


# ------------------------------------------------------------ the model

class LabelModel:
    def __init__(self, model_dir, device: str | None = None, min_conf: float = 0.80, regex_fallback: bool = True):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.device = device or get_device()[0]
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}   # 0:"O", 1:"B-TAG", ...
        self.min_conf, self.regex_fallback = min_conf, regex_fallback

    @torch.no_grad()
    def predict_spans(self, texts: list[str]) -> list[list[tuple[str, str, float]]]:
        """For each text: [(label, span_text, confidence), ...]."""
        out = []
        for i in range(0, len(texts), 64):
            chunk = [t[:MAX_LEN] for t in texts[i:i + 64]]
            enc = self.tok(chunk, return_offsets_mapping=True, truncation=True, max_length=64,
                           padding=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping").tolist()
            probs = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.softmax(-1).cpu()
            conf, ids = probs.max(-1)
            for j, text in enumerate(chunk):
                out.append(self._spans(text, offsets[j], enc.word_ids(j), ids[j].tolist(), conf[j].tolist()))
        return out

    def _spans(self, text, offsets, word_ids, ids, conf):
        """A word's first word-piece decides the word's label; consecutive
        words B-X, I-X, I-X form one span ("15 OR 30 AMP")."""
        words = {}
        for (a, b), w, t, p in zip(offsets, word_ids, ids, conf):
            if w is None or a == b:
                continue
            if w not in words:
                words[w] = [a, b, self.id2label[t], p]
            else:
                words[w][1] = b
        spans, cur = [], None
        for a, b, lab, p in (words[w] for w in sorted(words)):
            if lab.startswith("I-") and cur and cur[0] == lab[2:]:
                cur[2], cur[3] = b, cur[3] + [p]
                continue
            if cur:
                spans.append(cur)
            cur = [lab[2:], a, b, [p]] if lab != "O" else None
        if cur:
            spans.append(cur)
        return [(lab, text[a:b], sum(ps) / len(ps)) for lab, a, b, ps in spans]

    def load_page_labels(self, items: list[TextItem]) -> list[tuple[TextItem, dict]]:
        items = merge_split_labels(items)
        out = []
        for it, sps in zip(items, self.predict_spans([i.text for i in items])):
            got = False
            for label, span, conf in sps:
                v = to_value(label, span) if conf >= self.min_conf else None
                if v:
                    v["source"] = f"distilbert {conf:.2f}"
                    out.append((TextItem(span, it.box, it.conf, it.source), v))
                    got = True
            if not got and self.regex_fallback:          # model unsure -> old regex
                c = clean_ocr(it) if it.source == "ocr" else it
                v = parse(c) if c else None
                if v:
                    v["source"] = "regex fallback"
                    out.append((c, v))
        return out
