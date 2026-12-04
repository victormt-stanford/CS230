"""Symbol candidates from EPLAN vector geometry.

Wires are long axis-aligned lines; symbols are made of short strokes, diagonals
and arcs. Short primitives that touch each other are merged into components;
components are then grouped into symbol candidates.
"""
import math
import re

TAG_RE = re.compile(r"^[A-Z]{1,2}\d{3,4}[A-Z]+\d*$")
COLOR_CODES = ("BK BN RD OG YE GN BU VT GY WH PK GD TQ SR GNYE BKOG BUOG "
               "WHRD WHOG WHBU WHGN").split()


def drawing_area(page):
    """Exclude the border margin and the title block at the bottom."""
    W, H = page.width, page.height
    return (W * 0.02, H * 0.02, W * 0.995, H * 0.865)


def inside(b, area):
    return b[0] >= area[0] and b[1] >= area[1] and b[2] <= area[2] and b[3] <= area[3]


def primitives(page, max_short=14.0, max_diag=22.0, max_curve=24.0, max_dash=26.0):
    area = drawing_area(page)
    prims = []
    for l in page.lines:
        dx, dy = abs(l["x1"] - l["x0"]), abs(l["bottom"] - l["top"])
        d = math.hypot(dx, dy)
        axis = dx < 0.05 or dy < 0.05
        dashed = bool(l.get("dash") and l["dash"][0])
        keep = (d <= max_short) or (not axis and d <= max_diag) or (dashed and d <= max_dash)
        if keep:
            prims.append(("line", (l["x0"], l["top"], l["x1"], l["bottom"]), dashed))
    for c in page.curves:
        w, h = c["x1"] - c["x0"], c["bottom"] - c["top"]
        if max(w, h) <= max_curve:
            prims.append(("curve", (c["x0"], c["top"], c["x1"], c["bottom"]), False))
    for r in page.rects:
        if max(r["width"], r["height"]) <= max_short:
            prims.append(("rect", (r["x0"], r["top"], r["x1"], r["bottom"]), False))
    return [p for p in prims if inside(p[1], area)]


def gap(a, b):
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def components(boxes, link=1.2):
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: boxes[i][0])
    for a_i, i in enumerate(order):
        for j in order[a_i + 1:]:
            if boxes[j][0] - boxes[i][2] > link:
                break
            if gap(boxes[i], boxes[j]) <= link:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        b = boxes[idx[0]]
        for k in idx[1:]:
            b = union(b, boxes[k])
        out.append((b, idx))
    return out


def words(page):
    area = drawing_area(page)
    return [w for w in page.extract_words(keep_blank_chars=False)
            if inside((w["x0"], w["top"], w["x1"], w["bottom"]), area)]
