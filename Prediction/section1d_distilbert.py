"""Section 1d: DistilBERT token classifier that replaces the regex label parser.

Same job as section 1c, with a pretrained transformer:
Hugging Face `AutoModelForTokenClassification` on PyTorch, default checkpoint
`distilbert-base-cased` (cased on purpose: "BK", "E152CB", "L1" are codes and
upper case carries meaning).

How it fits the data
--------------------
The training data and the character-level labels come from section 1c
(synthetic GCCH-style labels with OCR noise + your real OCR items labelled by
the old regex). DistilBERT works on word pieces. Standard NER practice: only the FIRST
piece of each word is trained (its label = label of the word's first
character), the other pieces are ignored ("E152CB" -> "E" B-TAG, "##15",
"##2", "##CB" ignored). At prediction time the first piece's label is spread
over the whole word and mapped back to characters, so the output is exactly the same
(TextItem, {"kind": ...}) list as section 1 / 1c, and sections 2-4 do not change.

Train (first run downloads distilbert-base-cased, ~260 MB):
    python section1d_distilbert.py --ocr-json ocr_*.json --data both --epochs 3
Use:
    tagger = DistilBertLabelTagger("label_tagger_distilbert")
    labels = tagger.load_page_labels(items)
"""
from __future__ import annotations

import argparse
import random

import torch

from section1_page_text import TextItem, clean_ocr, parse
from SavePrediction import (KINDS, merge_split_labels, MAX_LEN, T2I, TAGS, get_device, spans, synthetic_example,
                                   to_value, weak_examples)

DEFAULT_MODEL = "distilbert-base-cased"
ID2LABEL = dict(enumerate(TAGS))


def _features(tok, text: str, char_tags: list[str]):
    """Word pieces + labels: first piece of each word gets the word's first-character
    label; [CLS]/[SEP] and continuation pieces get -100 (ignored by the loss)."""
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=64)
    labels, prev_word = [], None
    for (a, b), w in zip(enc.pop("offset_mapping"), enc.word_ids()):
        labels.append(T2I[char_tags[a]] if (w is not None and w != prev_word and a < b) else -100)
        prev_word = w
    enc = dict(enc)
    enc["labels"] = labels
    return enc


def _collate(tok, feats, device):
    feats = [dict(f) for f in feats]
    labels = [f.pop("labels") for f in feats]
    batch = tok.pad(feats, return_tensors="pt")
    L = batch["input_ids"].shape[1]
    batch["labels"] = torch.tensor([l + [-100] * (L - len(l)) for l in labels])
    return {k: v.to(device) for k, v in batch.items()}


def _char_tags_from_pieces(text: str, offsets, word_ids, piece_ids, piece_conf):
    """Spread each word's first-piece prediction over all characters of the word."""
    ids, conf = [0] * len(text), [1.0] * len(text)          # 0 = "O"
    first = {}
    for (a, b), w, t, p in zip(offsets, word_ids, piece_ids, piece_conf):
        if w is None or a == b:
            continue
        if w not in first:
            first[w] = (t, p)
            tag = TAGS[t]
            ids[a], conf[a] = t, p
            start = a + 1
        else:
            start = a
        t0, p0 = first[w]
        inside = T2I["I-" + TAGS[t0][2:]] if TAGS[t0] != "O" else 0
        for i in range(start, b):
            ids[i], conf[i] = inside, p0
    # spaces inside "15 OR 30 AMP" are not covered by any piece: bridge them
    for i, c in enumerate(text):
        if c == " " and 0 < i < len(text) - 1 and TAGS[ids[i - 1]] != "O" and TAGS[ids[i + 1]].startswith("I-"):
            ids[i] = T2I["I-" + TAGS[ids[i - 1]][2:]]
    return ids, conf


class DistilBertLabelTagger:
    """Drop-in replacement for section 1's load_page_labels()."""

    def __init__(self, model_dir, device: str | None = None, min_conf: float = 0.80, regex_fallback: bool = True):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.device = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.min_conf, self.regex_fallback = min_conf, regex_fallback

    @torch.no_grad()
    def tag(self, texts: list[str]):
        out = []
        for i in range(0, len(texts), 64):
            chunk = [t[:MAX_LEN] for t in texts[i:i + 64]]
            enc = self.tok(chunk, return_offsets_mapping=True, truncation=True, max_length=64,
                           padding=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping").tolist()
            word_ids = [enc.word_ids(j) for j in range(len(chunk))]
            probs = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.softmax(-1)
            conf, ids = probs.max(-1)
            for j, t in enumerate(chunk):
                cid, cconf = _char_tags_from_pieces(t, offsets[j], word_ids[j], ids[j].tolist(), conf[j].tolist())
                out.append(spans(t, cid, cconf))
        return out

    def load_page_labels(self, items: list[TextItem]) -> list[tuple[TextItem, dict]]:
        items = merge_split_labels([i for i in items if i.text.strip()])
        out = []
        for it, sps in zip(items, self.tag([i.text.strip() for i in items])):
            got = False
            for kind, span, conf in sps:
                v = to_value(kind, span) if conf >= self.min_conf else None
                if v and v["kind"] in ("tag", "size", "rating", "color", "wire_number"):
                    v["source"] = f"distilbert {conf:.2f}"
                    out.append((TextItem(span, it.box, it.conf, it.source), v))
                    got = True
            if not got and self.regex_fallback:              # unsure -> old regex path
                c = clean_ocr(it) if it.source == "ocr" else it
                v = parse(c) if c else None
                if v:
                    v["source"] = "regex fallback"
                    out.append((c, v))
        return out


def span_f1(tagger: DistilBertLabelTagger, examples) -> dict[str, float]:
    tp = {k: 0 for k in KINDS}; fp = dict(tp); fn = dict(tp)
    preds = tagger.tag([t for t, _ in examples])
    for (t, gold), p_sp in zip(examples, preds):
        g = {(k, s) for k, s, _ in spans(t, [T2I[z] for z in gold], [1.0] * len(gold))}
        p = {(k, s) for k, s, _ in p_sp}
        for k, s in p:
            (tp if (k, s) in g else fp)[k] += 1
        for k, s in g - p:
            fn[k] += 1
    res = {}
    for k in KINDS:
        pr = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else 0.0
        rc = tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else 0.0
        res[k] = round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0
    return res


def train(args) -> None:
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(0)
    torch.manual_seed(0)
    device = args.device or get_device()

    data = []
    if args.data in ("synthetic", "both"):
        data += [synthetic_example(args.noise) for _ in range(args.n_synthetic)]
    if args.data in ("weak", "both"):
        weak = weak_examples(args.ocr_json)
        data += weak * args.weak_repeat
        print(f"{len(weak)} weak-labelled items from {len(args.ocr_json)} OCR file(s)")
    val = [synthetic_example(args.noise) for _ in range(1000)]          # held out

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(TAGS), id2label=ID2LABEL, label2id=T2I,
        ignore_mismatched_sizes=True).to(device)          # True: also lets you re-train a fine-tuned folder
    feats = [_features(tok, t, g) for t, g in data]
    steps = args.epochs * ((len(feats) + args.batch - 1) // args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params, "
          f"{len(feats)} training sequences, device {device}")

    for ep in range(args.epochs):
        model.train()
        random.shuffle(feats)
        total = 0.0
        for i in range(0, len(feats), args.batch):
            batch = _collate(tok, [dict(f) for f in feats[i:i + args.batch]], device)
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        f1 = span_f1(DistilBertLabelTagger(args.out, device=device, regex_fallback=False), val)
        print(f"epoch {ep + 1}  loss {total / max(1, len(feats) // args.batch):.4f}  val span-F1 {f1}")
    print(f"saved {args.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="any HF encoder: distilbert-base-cased, bert-base-cased, ...")
    ap.add_argument("--data", choices=["synthetic", "weak", "both"], default="both")
    ap.add_argument("--ocr-json", nargs="*", default=[])
    ap.add_argument("--n-synthetic", type=int, default=10000)
    ap.add_argument("--weak-repeat", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="label_tagger_distilbert")
    train(ap.parse_args())
