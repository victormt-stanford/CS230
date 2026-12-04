"""Remove coloured (non-gray) stroked/filled paths from a PDF: hand-drawn markup."""
import sys
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, NameObject
PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"}
def gray(vals):
    v = [float(x) for x in vals]
    return max(v) - min(v) < 0.05 if len(v) == 3 else True
src, dst = sys.argv[1], sys.argv[2]
r = PdfReader(src); w = PdfWriter()
removed = 0
for page in r.pages:
    cs = ContentStream(page.get_contents(), r)
    stroke_ok, fill_ok, stack, ops = True, True, [], []
    for operands, op in cs.operations:
        if op == b"q": stack.append((stroke_ok, fill_ok))
        elif op == b"Q" and stack: stroke_ok, fill_ok = stack.pop()
        elif op == b"RG": stroke_ok = gray(operands)
        elif op == b"rg": fill_ok = gray(operands)
        elif op in (b"G", b"K"): stroke_ok = True
        elif op in (b"g", b"k"): fill_ok = True
        if op in PAINT and ((op in (b"S", b"s") and not stroke_ok) or (op in (b"f", b"F", b"f*") and not fill_ok)
                            or (op in (b"B", b"B*", b"b", b"b*") and not (stroke_ok and fill_ok))):
            op = b"n"; removed += 1
        ops.append((operands, op))
    cs.operations = ops
    page[NameObject("/Contents")] = cs
    w.add_page(page)
w.write(dst); print("removed paths:", removed)
