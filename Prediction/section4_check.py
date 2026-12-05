"""Section 4: decide if each breaker's wire size meets GCCH, using rules READ
FROM THE SPEC TEXT (NLP), and report PASS / FAIL / REVIEW.

Where the NLP is
----------------
4a  Clause retrieval (Sentence-BERT). The spec is split into numbered clauses.
    For the side we check ("line" = conductors feeding the breaker, "load" =
    conductors the breaker protects) we embed a plain-English question and the
    clauses, and pick the clause with the highest cosine similarity that also
    contains a table. No clause number is hard-coded, so when you swap in the
    real GCCH text the right table is found by meaning, not by position.
4b  Information extraction. Inside that clause every "rating ... size" line is
    parsed into a rule row: (max breaker amps, minimum mm² / AWG). The clause
    number and text travel with every result, so the report quotes the spec.
4c  The decision itself is a plain comparison. A safety check should never be
    a fuzzy guess; the model's job is to find and read the rule, not to vote.

Status
    PASS    labelled size >= minimum from the spec for the breaker rating
    FAIL    labelled size <  minimum  (report says the required size and clause)
    REVIEW  something needed is missing: size unreadable, no size on that side,
            no rating, rating outside the table, or no matching clause

Inputs: circuits from section 3 (label_circuits), the spec text/PDF.
"""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from section3_labels import BreakerCircuit

# AWG -> mm² so prints in either unit compare against tables in either unit.
AWG_MM2 = {22: 0.33, 20: 0.52, 18: 0.82, 16: 1.31, 14: 2.08, 12: 3.31, 10: 5.26,
           8: 8.37, 6: 13.3, 4: 21.2, 3: 26.7, 2: 33.6, 1: 42.4}

# The question asked of the spec for each side (edit the wording, not the code).
SIDE_QUERIES = {
    "line": "minimum size of the supply conductors that feed a circuit breaker from the main "
            "power distribution, line side of the breaker, by breaker rating",
    "load": "minimum size of the load conductors protected by a circuit breaker, load side, "
            "conductor ampacity not less than the breaker rating",
}


# ---------------------------------------------------------------- 4a. spec -> clauses

def read_spec(path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pymupdf
        return "\n".join(p.get_text("text") for p in pymupdf.open(str(path)))
    return path.read_text(encoding="utf-8", errors="ignore")


_CLAUSE_RE = re.compile(r"^\s*([A-Z]\.\d+(?:\.\d+)*)\.?\s+(.*)$")


def split_clauses(text: str) -> list[dict]:
    """'E.4.2 Branch circuit ...' starts a clause; following lines belong to it.
    Lines are kept (not joined) so table rows stay one per line."""
    clauses, cur = [], None
    for line in text.splitlines():
        m = _CLAUSE_RE.match(line)
        if m:
            cur = {"clause": m.group(1), "lines": [m.group(2)]}
            clauses.append(cur)
        elif cur and line.strip():
            cur["lines"].append(line.strip())
    for c in clauses:
        c["text"] = " ".join(c["lines"])
    return clauses


class Matcher:
    """Sentence-BERT if installed (pip install sentence-transformers), otherwise
    a TF-IDF cosine so the code still runs. Pass a fine-tuned model folder
    (train/finetune_sbert.py) as model_name to use your own encoder."""

    def __init__(self, model_name: str | None = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model, self.backend = None, "TF-IDF fallback"
        if model_name:
            try:
                from sentence_transformers import SentenceTransformer
                self.model, self.backend = SentenceTransformer(model_name), model_name
            except Exception as e:
                print(f"[section4] Sentence-BERT unavailable ({type(e).__name__}); using TF-IDF")

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if self.model is not None:
            e = self.model.encode([query] + texts, normalize_embeddings=True)
            return [float(e[0] @ v) for v in e[1:]]
        # TF-IDF cosine: words that appear in every clause ("conductor", "breaker")
        # count little; distinguishing words ("load", "supply", "protected") count a lot.
        tok = lambda s: Counter(re.findall(r"[a-z]+", s.lower()))
        docs = [tok(t) for t in texts]
        idf = {w: math.log((1 + len(docs)) / (1 + sum(w in d for d in docs))) + 1 for d in docs for w in d}
        vec = lambda c: {w: n * idf.get(w, 0.0) for w, n in c.items()}
        q = vec(tok(query))
        out = []
        for d in docs:
            v = vec(d)
            num = sum(q[k] * v.get(k, 0.0) for k in q)
            den = math.sqrt(sum(x * x for x in q.values())) * math.sqrt(sum(x * x for x in v.values()))
            out.append(num / den if den else 0.0)
        return out


# ---------------------------------------------------------------- 4b. clause -> rule rows

_ROW_AMPS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:A|AMP|AMPS)\b", re.I)
_ROW_MM2 = re.compile(r"(\d+(?:[.,]\d+)?)\s*mm\s*(?:2|²)", re.I)
_ROW_AWG = re.compile(r"(\d{1,2})\s*AWG", re.I)


@dataclass
class SizeRule:
    side: str
    clause: str
    clause_text: str
    similarity: float
    rows: list[tuple[float, float]]           # (max_amps, min_mm2), sorted by amps
    model: str = ""


def extract_rows(lines: list[str]) -> list[tuple[float, float]]:
    rows = []
    for line in lines:
        a, mm, awg = _ROW_AMPS.search(line), _ROW_MM2.search(line), _ROW_AWG.search(line)
        if a and (mm or awg):
            size = float(mm.group(1).replace(",", ".")) if mm else AWG_MM2.get(int(awg.group(1)))
            if size:
                rows.append((float(a.group(1)), size))
    return sorted(rows)


def load_size_rules(spec_path, model_name: str | None = "sentence-transformers/all-MiniLM-L6-v2",
                    min_rows: int = 2) -> dict[str, SizeRule | None]:
    """Run ONCE before the image loop. Returns {"line": SizeRule, "load": SizeRule}."""
    clauses = split_clauses(read_spec(spec_path))
    matcher = Matcher(model_name)
    out = {}
    for side, query in SIDE_QUERIES.items():
        sims = matcher.scores(query, [c["text"] for c in clauses])
        best = None
        for i in sorted(range(len(clauses)), key=lambda i: -sims[i]):
            rows = extract_rows(clauses[i]["lines"])
            if len(rows) >= min_rows:                 # must actually contain a table
                c = clauses[i]
                best = SizeRule(side, c["clause"], c["text"][:300], round(sims[i], 3), rows, matcher.backend)
                break
        out[side] = best
    return out


def required_mm2(rule: SizeRule, amps: float) -> float | None:
    for max_a, mm2 in rule.rows:
        if amps <= max_a:
            return mm2
    return None                                   # rating above the table


# ---------------------------------------------------------------- 4c. check

@dataclass
class CheckResult:
    breaker_id: str
    tag: str
    box: tuple
    ratings: list[float]
    amps_checked: float | None
    side: str
    wires: list[str]
    sizes: list[str]
    required: str
    clause: str
    status: str                                   # PASS | FAIL | REVIEW
    reason: str
    evidence: list[str] = field(default_factory=list)


def _mm2(cl) -> float | None:
    if cl.size_mm2:
        return cl.size_mm2
    return AWG_MM2.get(cl.size_awg) if cl.size_awg else None


def check_wire_sizes(circuits: list[BreakerCircuit], rules: dict, side: str = "line",
                     rating_policy: str = "max") -> list[CheckResult]:
    """side: "line" (conductors feeding terminals 1/3/5) or "load" (2/4/6).
    rating_policy for "15 OR 30 AMP": "max" checks 30 A (worst case), "min" 15 A."""
    rule = rules.get(side)
    out = []
    for c in circuits:
        conds = [cl for cl in c.conductors if cl.conductor.side == side]
        sized = [cl for cl in conds if _mm2(cl)]
        wires = [cl.wire_number or "?" for cl in conds]
        sizes = sorted({f"{cl.size_mm2:g} mm²" if cl.size_mm2 else f"#{cl.size_awg} AWG" for cl in sized})
        amps = (max(c.rating_amps) if rating_policy == "max" else min(c.rating_amps)) if c.rating_amps else None
        r = CheckResult(c.det.id, c.tag or "(tag not read)", c.det.box, c.rating_amps, amps, side,
                        wires, sizes, "", rule.clause if rule else "", "REVIEW", "",
                        sorted({e for cl in conds for e in cl.evidence}))
        need = required_mm2(rule, amps) if (rule and amps is not None) else None
        if need is not None:
            r.required = f"{need:g} mm²"
        if rule is None:
            r.reason = f"no {side}-side sizing clause found in the spec"
        elif amps is None:
            r.reason = "breaker rating not read"
        elif any(cl.size_unreadable for cl in conds):
            r.reason = "size label found but its number could not be read"
        elif not sized:
            r.reason = f"no size label on the {side}-side conductors"
        elif need is None:
            r.reason = f"{amps:g} A is above the largest rating in {rule.clause}"
        else:
            smallest = min(_mm2(cl) for cl in sized)
            if smallest >= need:
                r.status = "PASS"
                r.reason = f"{smallest:g} mm² >= {need:g} mm² required for {amps:g} A ({rule.clause})"
            else:
                r.status = "FAIL"
                r.reason = (f"{smallest:g} mm² < {need:g} mm² required for {amps:g} A ({rule.clause}); "
                            f"use at least {need:g} mm² or a smaller breaker")
        out.append(r)
    return out


# ---------------------------------------------------------------- 4d. outputs

def write_csv(results: list[CheckResult], path, page: str = "") -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["page", "breaker", "tag", "rating_A", "checked_A", "side", "wires", "size",
                    "required_min", "gcch_clause", "status", "reason"])
        for r in results:
            w.writerow([page, r.breaker_id, r.tag, " or ".join(f"{a:g}" for a in r.ratings),
                        "" if r.amps_checked is None else f"{r.amps_checked:g}", r.side, " ".join(r.wires),
                        " / ".join(r.sizes), r.required, r.clause, r.status, r.reason])


COLORS = {"PASS": (0, 160, 0), "FAIL": (0, 0, 230), "REVIEW": (0, 140, 255)}   # BGR


def draw_results(image_path, results: list[CheckResult], out_path) -> None:
    """Coloured box + status on each breaker. Use your combined _pred + traced image."""
    import cv2
    img = cv2.imread(str(image_path))
    for r in results:
        x0, y0, x1, y1 = (int(v) for v in r.box)
        col = COLORS[r.status]
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), col, 4)
        text = f"{r.status} {r.sizes[0] if r.sizes else '?'} / {r.amps_checked:g}A" if r.amps_checked else r.status
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx, ty = x1 + 8, y0 + th + 2
        cv2.rectangle(img, (tx - 2, ty - th - 4), (tx + tw + 2, ty + 4), (255, 255, 255), -1)
        cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(str(out_path), img)


def print_results(results: list[CheckResult], rules: dict) -> None:
    for side, rule in rules.items():
        if rule:
            print(f"[{side} side] clause {rule.clause} (similarity {rule.similarity}, {rule.model}): "
                  f"{', '.join(f'<={a:g} A -> {m:g} mm²' for a, m in rule.rows)}")
        else:
            print(f"[{side} side] no clause with a size table found")
    print()
    for r in results:
        print(f"{r.status:6} {r.tag:14} {' or '.join(f'{a:g}' for a in r.ratings) or '?':>9} A  "
              f"{r.side}: {' / '.join(r.sizes) or '-':10} need {r.required or '-':8}  {r.reason}")
