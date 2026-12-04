"""Extract symbol candidates from every page and group identical shapes."""
import glob, json, os, pickle, sys, collections
from multiprocessing import Pool
import pdfplumber
from geom import primitives, components, words, TAG_RE, COLOR_CODES

FILES = sorted(glob.glob('/mnt/user-data/uploads/section E only/*.pdf'))
MIN_SIDE = 4.5   # pt; smaller blobs are wire ticks / connection dots


def signature(prims, box):
    """Translation-invariant description of a component's geometry."""
    x0, y0 = box[0], box[1]
    items = sorted((t, round((b[0]-x0)*2)/2, round((b[1]-y0)*2)/2,
                    round((b[2]-x0)*2)/2, round((b[3]-y0)*2)/2, int(d))
                   for t, b, d in prims)
    return hash(tuple(items))


def page_candidates(args):
    fi, pi = args
    f = FILES[fi]
    try:
        page = pdfplumber.open(f).pages[pi]
        pr = primitives(page)
        comps = components([p[1] for p in pr], link=1.5)
        ws = words(page)
    except Exception as e:
        return fi, pi, None, str(e)
    cands = []
    for box, idx in comps:
        w, h = box[2]-box[0], box[3]-box[1]
        if max(w, h) < MIN_SIDE:
            continue
        ps = [pr[i] for i in idx]
        cands.append({"box": box, "n": len(ps), "sig": signature(ps, box),
                      "size": (round(w, 1), round(h, 1))})
    tags = [(w["text"], (w["x0"], w["top"], w["x1"], w["bottom"])) for w in ws if TAG_RE.match(w["text"])]
    cols = [(w["text"], (w["x0"], w["top"], w["x1"], w["bottom"])) for w in ws if w["text"] in COLOR_CODES]
    return fi, pi, {"cands": cands, "tags": tags, "colors": cols,
                    "W": page.width, "H": page.height}, None


if __name__ == "__main__":
    jobs = []
    for fi, f in enumerate(FILES):
        n = len(pdfplumber.open(f).pages)
        jobs += [(fi, pi) for pi in range(n)]
    with Pool(os.cpu_count()) as pool:
        res = pool.map(page_candidates, jobs, chunksize=2)
    data = {}
    for fi, pi, d, err in res:
        if err:
            print("ERR", FILES[fi], pi, err)
        else:
            data[(fi, pi)] = d
    pickle.dump({"files": FILES, "pages": data}, open("cands.pkl", "wb"))
    sigs = collections.Counter(c["sig"] for d in data.values() for c in d["cands"])
    total = sum(sigs.values())
    print("pages", len(data), "candidates", total, "distinct shapes", len(sigs))
    cum = 0
    for k, (s, n) in enumerate(sigs.most_common()):
        cum += n
        if k in (10, 25, 50, 100, 200, 400):
            print(f"top {k}: {cum/total:.0%} of candidates")
