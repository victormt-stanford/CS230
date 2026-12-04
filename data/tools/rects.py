"""Closed solid rectangles from vector lines, and matching them to device tags."""
import re

TOL = 1.5
BOX_CLASSES = {  # tag suffix -> class, for devices drawn as a generic rectangle
    "PWS": "power_supply", "PWSCONTROL": "power_supply",
    "SRM": "safety_relay", "SR": "safety_relay",
    "VFD": "drive", "MM": "drive", "SM": "drive", "VSM": "drive",
    "HMI": "hmi", "PLC": "plc_module", "NS": "control_module",
}
SUF = re.compile(r"^[A-Z]{1,2}\d{3,4}([A-Z]+?)\d*$")


def _merge(segs):
    """segs: (fixed, a, b) with a<b; merge touching collinear pieces."""
    segs.sort()
    out = []
    for f, a, b in segs:
        if out and abs(out[-1][0] - f) < 0.3 and a <= out[-1][2] + 8:
            out[-1][2] = max(out[-1][2], b)
        else:
            out.append([f, a, b])
    return out


def rectangles(page, min_side=18):
    H, V = [], []
    for l in page.lines:
        if l.get("dash") and l["dash"][0]:
            continue
        x0, x1, y0, y1 = l["x0"], l["x1"], l["top"], l["bottom"]
        if abs(y1 - y0) < 0.1 and x1 - x0 > 2:
            H.append((y0, x0, x1))
        elif abs(x1 - x0) < 0.1 and y1 - y0 > 2:
            V.append((x0, y0, y1))
    for r in page.rects:  # pdf 're' operators
        if r["width"] >= min_side and r["height"] >= min_side:
            H += [(r["top"], r["x0"], r["x1"]), (r["bottom"], r["x0"], r["x1"])]
            V += [(r["x0"], r["top"], r["bottom"]), (r["x1"], r["top"], r["bottom"])]
    H, V = _merge(H), _merge(V)
    V = [v for v in V if v[2] - v[1] >= min_side]
    H = [h for h in H if h[2] - h[1] >= min_side]
    found = []
    for i, (xa, ta, ba) in enumerate(V):
        for xb, tb, bb in V[i + 1:]:
            if xb - xa < min_side:
                continue
            top, bot = max(ta, tb), min(ba, bb)
            if bot - top < min_side:
                continue
            # need horizontal edges spanning xa..xb at some y in both verticals' range
            ys = [y for y, a, b in H if a <= xa + TOL and b >= xb - TOL and top - TOL <= y <= bot + TOL]
            if len(ys) >= 2:
                y0, y1 = min(ys), max(ys)
                if y1 - y0 >= min_side and ta <= y0 + TOL and tb <= y0 + TOL and ba >= y1 - TOL and bb >= y1 - TOL:
                    found.append((xa, y0, xb, y1))
    return list(set(found))


def box_devices(page, tags, area):
    rects = [r for r in rectangles(page)
             if (r[2] - r[0]) * (r[3] - r[1]) < 0.25 * (area[2] - area[0]) * (area[3] - area[1])]
    out = []
    for t, b in tags:
        m = SUF.match(t)
        if not m or m.group(1) not in BOX_CLASSES:
            continue
        cx = (b[0] + b[2]) / 2
        best = None
        for r in rects:
            inside = r[0] - 1 <= b[0] and b[2] <= r[2] + 1 and r[1] - 1 <= b[1] and b[3] <= r[3] + 1
            above = r[0] - 2 <= cx <= r[2] + 2 and -3 <= r[1] - b[3] <= 20
            if inside or above:
                a = (r[2] - r[0]) * (r[3] - r[1])
                if best is None or a < best[0]:
                    best = (a, r)
        if best:
            out.append((BOX_CLASSES[m.group(1)], t, best[1]))
    # one box per rectangle (two tags may share it)
    seen, uniq = set(), []
    for c, t, r in out:
        key = tuple(round(v) for v in r)
        if key not in seen:
            seen.add(key)
            uniq.append((c, t, r))
    return uniq
