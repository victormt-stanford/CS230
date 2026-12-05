"""Section 3: attach the labels to the conductors traced in section 2.

For every breaker we want:
    tag      E152CB                 (text just above / next to the box)
    rating   [15, 30] A             ("15 OR 30 AMP" just below the box)
    and for every traced conductor:
    wire_number  1041L1             (text sitting on top of the conductor)
    size         16 mm²             (label whose TICK crosses the conductor)
    color        BK                 (R-CNN wire_BK box at the top of the tick, text as backup)

How a size label is tied to its conductors (EPLAN convention on GCCH prints):
a "16 mm² / BK" label sits above a short vertical tick, and the tick crosses
every conductor the label applies to. Section 2 already recorded each vertical
stroke crossing a conductor ("crossings"). Here we keep the short ones whose
top end touches a label: those are ticks, and every conductor of THIS breaker
that the tick crosses gets the label. Distance alone is never used to give a
size to a breaker, so a neighbour's label cannot be picked up by mistake.

Inputs: dets (section 1b), items (section 1, raw text list),
        conductors = trace_all_breakers(...) (section 2)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from section1_page_text import TextItem, clean_ocr, load_page_labels
from SavePrediction import Detection
from section2_trace import Conductor


@dataclass
class LabelGroup:
    """One size/colour label: the R-CNN wire_* box plus the text around it."""
    box: tuple[float, float, float, float]
    color: str | None = None           # from the detector class, e.g. wire_BK -> BK
    color_text: str | None = None      # from OCR, used if there is no detector box
    size_mm2: float | None = None
    size_awg: int | None = None
    size_unreadable: bool = False      # "mm²" seen but the number was not read
    source: str = ""                   # e.g. "D010 wire_BK + text '16 mm²'"


@dataclass
class ConductorLabels:
    conductor: Conductor
    wire_number: str | None = None
    size_mm2: float | None = None
    size_awg: int | None = None
    size_unreadable: bool = False
    color: str | None = None
    how: str = "none"                  # "tick" | "position" | "none"
    evidence: list[str] = field(default_factory=list)


@dataclass
class BreakerCircuit:
    det: Detection
    tag: str | None = None
    rating_amps: list[float] = field(default_factory=list)
    conductors: list[ConductorLabels] = field(default_factory=list)


def _gap(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


# ---------------------------------------------------------------- 3a. tag and rating

def assign_tags_and_ratings(breakers: list[Detection], labels, max_dist: float = 60) -> dict[str, dict]:
    """Each tag / rating text goes to its NEAREST breaker box (greedy, one owner),
    so E164CB's tag cannot also be given to E158CB."""
    out = {b.id: {"tag": None, "rating": []} for b in breakers}
    for kind, key in (("tag", "tag"), ("rating", "rating")):
        pairs = sorted((_gap(b.box, it.box), b.id, it, p)
                       for b in breakers for it, p in labels if p["kind"] == kind)
        taken_b, taken_t = set(), set()
        for d, bid, it, p in pairs:
            if d > max_dist or bid in taken_b or id(it) in taken_t:
                continue
            out[bid][key] = p["tag"] if kind == "tag" else p["amps"]
            taken_b.add(bid)
            taken_t.add(id(it))
    return out


# ---------------------------------------------------------------- 3b. label groups

def build_label_groups(dets: list[Detection], labels, items: list[TextItem]) -> list[LabelGroup]:
    groups: list[LabelGroup] = []
    sizes = [(it, p) for it, p in labels if p["kind"] == "size"]
    colors = [(it, p) for it, p in labels if p["kind"] == "color"]
    used = set()
    for d in dets:
        if not d.label.startswith("wire_"):
            continue
        g = LabelGroup(box=d.box, color=d.label.split("_", 1)[1], source=f"{d.id} {d.label}")
        for it, p in sizes:                       # size text sits right above the colour box
            dy = d.box[1] - it.box[3]
            if -6 <= dy <= 30 and it.box[0] - 15 <= (d.box[0] + d.box[2]) / 2 <= it.box[2] + 15:
                g.size_mm2, g.size_awg = p.get("mm2"), p.get("awg")
                g.box = _union(g.box, it.box)
                g.source += f" + text '{it.text}'"
                used.add(id(it))
                break
        else:
            for it in items:                      # "mm²" read but the number lost
                dy = d.box[1] - it.box[3]
                if "mm" in it.text and -6 <= dy <= 30 and it.box[0] - 15 <= (d.box[0] + d.box[2]) / 2 <= it.box[2] + 15:
                    g.size_unreadable = True
                    g.box = _union(g.box, it.box)
                    g.source += f" + text '{it.text}' (number unreadable)"
                    break
        for it, p in colors:
            if _gap(d.box, it.box) < 4:
                g.color_text = p["color"]
        groups.append(g)
    for it, p in sizes:                           # size labels the detector missed
        if id(it) in used:
            continue
        g = LabelGroup(box=it.box, size_mm2=p.get("mm2"), size_awg=p.get("awg"), source=f"text '{it.text}' only")
        for cit, cp in colors:
            dy = cit.box[1] - it.box[3]
            if -6 <= dy <= 30 and abs((cit.box[0] + cit.box[2]) / 2 - (it.box[0] + it.box[2]) / 2) < 30:
                g.color_text = cp["color"]
                g.box = _union(g.box, cit.box)
        groups.append(g)
    return groups


# ---------------------------------------------------------------- 3c. ticks -> conductors

def _apply(cl: ConductorLabels, g: LabelGroup, how: str, why: str) -> None:
    cl.size_mm2, cl.size_awg, cl.size_unreadable = g.size_mm2, g.size_awg, g.size_unreadable
    cl.color = g.color or g.color_text
    cl.how = how
    cl.evidence.append(f"{why}: {g.source}")


def attach_labels(circuit: BreakerCircuit, conds: list[Conductor], groups: list[LabelGroup],
                  labels, tick_max: int = 150, reach: int = 30) -> None:
    cls = [ConductorLabels(c) for c in conds]
    horizontal = [cl for cl in cls if cl.conductor.edge in ("left", "right")]

    # 1) ticks: short vertical strokes on our conductors whose top touches a label group
    seen = set()
    for cl in horizontal:
        for x, top, bot in cl.conductor.crossings:
            if bot - top > tick_max or (x, top, bot) in seen:
                continue
            seen.add((x, top, bot))
            for g in groups:
                gx0, gy0, gx1, gy1 = g.box
                if gx0 - 10 <= x <= gx1 + 10 and -6 <= top - gy1 <= reach:
                    for other in horizontal:      # every conductor of this breaker the tick crosses
                        oxa, oxb = sorted((other.conductor.start[0], other.conductor.end[0]))
                        if (oxa <= x <= oxb and top - 3 <= other.conductor.start[1] <= bot + 3
                                and other.how != "tick"):
                            _apply(other, g, "tick", f"tick at x={x} (y {top}-{bot})")
                    break

    # 2) fallback: a label group sitting directly on top of the conductor
    for cl in horizontal:
        if cl.how != "none":
            continue
        y = cl.conductor.start[1]
        xa, xb = sorted((cl.conductor.start[0], cl.conductor.end[0]))
        for g in groups:
            if xa <= (g.box[0] + g.box[2]) / 2 <= xb and 0 <= y - g.box[3] <= 12:
                _apply(cl, g, "position", "label directly on the conductor")
                break

    # 3) wire number: text sitting just above the conductor, nearest to the breaker
    for cl in cls:
        c = cl.conductor
        if c.edge not in ("left", "right"):
            continue
        y = c.start[1]
        xa, xb = sorted((c.start[0], c.end[0]))
        best = None
        for it, p in labels:
            if p["kind"] != "wire_number":
                continue
            cx = (it.box[0] + it.box[2]) / 2
            if xa <= cx <= xb and -2 <= y - it.box[3] <= 22:
                d = abs(cx - c.start[0])
                if best is None or d < best[0]:
                    best = (d, it.text)
        if best:
            cl.wire_number = best[1]
    circuit.conductors = cls


# ---------------------------------------------------------------- 3d. main entry

def label_circuits(dets: list[Detection], items: list[TextItem],
                   conductors: dict[str, list[Conductor]], label_fn=None) -> list[BreakerCircuit]:
    """Main entry. items = the same raw text list you gave trace_all_breakers.
    label_fn: how text becomes labels. None = section 1 regex; pass
    tagger.load_page_labels to use the trained model (section 1c / 1d)."""
    labels = (label_fn or load_page_labels)(items)
    items = [c for c in (clean_ocr(i) if i.source == "ocr" else i for i in items) if c]
    breakers = [d for d in dets if d.id in conductors]
    tr = assign_tags_and_ratings(breakers, labels)
    groups = build_label_groups(dets, labels, items)
    out = []
    for b in breakers:
        circ = BreakerCircuit(b, tr[b.id]["tag"], tr[b.id]["rating"])
        attach_labels(circ, conductors[b.id], groups, labels)
        out.append(circ)
    return out


def print_circuits(circuits: list[BreakerCircuit]) -> None:
    for c in circuits:
        print(f"\n{c.det.id} {c.tag or '(tag not read)'}  rating={c.rating_amps or '(not read)'} A")
        for cl in c.conductors:
            k = cl.conductor
            size = (f"{cl.size_mm2:g} mm²" if cl.size_mm2 else f"#{cl.size_awg} AWG" if cl.size_awg
                    else "size unreadable" if cl.size_unreadable else "-")
            print(f"   {k.side:4} {k.edge:6} y={k.start[1]:4}  wire={cl.wire_number or '-':8} "
                  f"size={size:15} color={cl.color or '-':5} via={cl.how}")
            for e in cl.evidence:
                print(f"          {e}")
