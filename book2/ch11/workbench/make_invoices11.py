"""make_invoices11: 300 fictional supplier invoices as PDF files, and the text two extraction modes get from them
(chapter 11, Volume II). Seed 1101; every value is drawn from the series Rng, so the files are the same each run.

Six fictional suppliers use three layouts:
  A  label and value on one line ("Invoice no: BW-2601"), ISO dates, decimal points
  B  a header grid: a row of labels, the row of values under it; line-item table; ISO dates
  C  label and value on one line, but dates as 02.01.2026 and amounts as 1.234,56 (the supplier's own convention)
One invoice in four is "scanned": its layout text passes through simulated OCR confusions (O/0, l/1, S/5, B/8, a
dropped decimal separator) at a stated rate. Tax is a flat 20% rate chosen for the exercise.

Writes: pdf/INV-xxx.pdf (reportlab, invariant mode), text_plain/ and text_layout/ (pypdf extract_text in its plain
and layout modes; the scanned ones get the OCR noise applied to both), truth11.csv (every field) and lines11.csv
(every line item). The text files are committed, so the rest of the chapter needs neither reportlab nor pypdf.
Run: python make_invoices11.py   (about 10 seconds)
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "workbench" / "data").is_dir()) / "workbench" / "data"))
from rng import Rng  # noqa: E402

R = Rng(1101)
N = 300
SCAN_SHARE, OCR_RATE = 0.25, 0.06
SUPPLIERS = [  # code, name, address, layout, has purchase orders
    ("BW", "Brightwell Supplies Ltd", "Mill Lane 4, Westford", "A", True),
    ("OT", "Orchard Textiles Ltd", "Weavers Yard 9, Eastbury", "A", False),
    ("KM", "Kestrel Metals GmbH", "Hafenstrasse 12, Nordhaven", "B", True),
    ("LP", "Larch Packaging Ltd", "Dock Road 21, Southport", "B", False),
    ("FH", "Falke Hydraulik GmbH", "Ringstrasse 3, Altburg", "C", True),
    ("MV", "Moselle Verre SARL", "Rue du Port 8, Vieilleville", "C", False),
]
ITEMS = ["Steel brackets", "Bolts M8 (box)", "Cable ties (pack)", "Cotton fabric (m)", "Shipping cartons", "Seal kit",
         "Hydraulic hose 1 m", "Glass jars (case)", "Pallet wrap", "Valve block", "Label rolls", "Work gloves (pair)"]
CONFUSE = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "B": "8"}


def money(x, style):
    s = f"{x:,.2f}"
    return s.replace(",", "#").replace(".", ",").replace("#", ".") if style == "C" else s


def make():
    out, lines = [], []
    seq = {s[0]: 2600 + 10 * i for i, s in enumerate(SUPPLIERS)}
    for k in range(N):
        code, name, addr, lay, has_po = SUPPLIERS[R.index(len(SUPPLIERS))]
        seq[code] += 1 + R.index(3)
        no = f"{code}-{seq[code]}"
        day = 1 + R.index(28)
        month = 1 + R.index(6)
        date = f"2026-{month:02d}-{day:02d}"
        items = []
        for _ in range(2 + R.index(4)):
            q = 1 + R.index(50)
            u = round(2 + R.uniform(0, 398), 2)
            items.append((ITEMS[R.index(len(ITEMS))], q, u, round(q * u, 2)))
        net = round(sum(i[3] for i in items), 2)
        vat = round(0.2 * net, 2)
        total = round(net + vat, 2)
        po = f"PO-{100 + R.index(900)}" if has_po and R.chance(0.7) else ""
        scanned = R.chance(SCAN_SHARE)
        out.append({"file": f"INV-{k + 1:03d}", "invoice_no": no, "date": date, "supplier": name, "net": f"{net:.2f}",
                    "vat": f"{vat:.2f}", "total": f"{total:.2f}", "po_number": po, "layout": lay, "scanned": int(scanned),
                    "address": addr, "items": items})
        for d, q, u, a in items:
            lines.append({"file": f"INV-{k + 1:03d}", "description": d, "qty": q, "unit_price": f"{u:.2f}", "amount": f"{a:.2f}"})
    return out, lines


def draw(inv, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    lay = inv["layout"]
    d = inv["date"]
    date = f"{d[8:10]}.{d[5:7]}.{d[0:4]}" if lay == "C" else d
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 800, inv["supplier"])
    c.setFont("Helvetica", 9)
    c.drawString(50, 786, inv["address"])
    c.drawString(50, 760, "Bill to: Alder and Finch Trading, Quay Street 2, Harbourtown")
    if lay == "B":
        cols = [("Invoice no", inv["invoice_no"]), ("Date", date)] + ([("PO", inv["po_number"])] if inv["po_number"] else [])
        for j, (lab, val) in enumerate(cols):
            c.drawString(330 + 90 * j, 800, lab)
            c.drawString(330 + 90 * j, 788, val)
    else:
        rows = [("Invoice no", inv["invoice_no"]), ("Invoice date", date)] + ([("Purchase order", inv["po_number"])] if inv["po_number"] else [])
        for j, (lab, val) in enumerate(rows):
            c.drawString(330, 800 - 12 * j, f"{lab}: {val}")
    y = 720
    for h, x in (("Description", 50), ("Qty", 300), ("Unit price", 360), ("Amount", 460)):
        c.drawString(x, y, h)
    for desc, q, u, a in inv["items"]:
        y -= 14
        c.drawString(50, y, desc)
        c.drawRightString(320, y, str(q))
        c.drawRightString(420, y, money(u, lay))
        c.drawRightString(520, y, money(a, lay))
    for j, (lab, val) in enumerate((("Net", inv["net"]), ("VAT 20%", inv["vat"]), ("Total EUR", inv["total"]))):
        c.drawString(360, y - 30 - 14 * j, lab)
        c.drawRightString(520, y - 30 - 14 * j, money(float(val), lay))
    c.save()


def ocr_noise(text, rng):
    out = []
    for ch in text:
        if ch in CONFUSE and rng.chance(OCR_RATE):
            out.append(CONFUSE[ch])
        elif ch in ".," and rng.chance(OCR_RATE / 3):
            continue
        else:
            out.append(ch)
    return "".join(out)


def main():
    import pypdf
    invs, lines = make()
    for sub in ("pdf", "text_plain", "text_layout"):
        (HERE / sub).mkdir(exist_ok=True)
    noise = Rng(1102)
    for inv in invs:
        pdf = HERE / "pdf" / f"{inv['file']}.pdf"
        draw(inv, pdf)
        page = pypdf.PdfReader(str(pdf)).pages[0]
        plain, layout = page.extract_text(), page.extract_text(extraction_mode="layout")
        if inv["scanned"]:
            plain, layout = ocr_noise(plain, noise), ocr_noise(layout, noise)
        (HERE / "text_plain" / f"{inv['file']}.txt").write_text(plain + "\n", encoding="utf-8")
        (HERE / "text_layout" / f"{inv['file']}.txt").write_text(layout.rstrip() + "\n", encoding="utf-8")
    keys = ["file", "invoice_no", "date", "supplier", "net", "vat", "total", "po_number", "layout", "scanned"]
    with open(HERE / "truth11.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: i[k] for k in keys} for i in invs)
    with open(HERE / "lines11.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["file", "description", "qty", "unit_price", "amount"])
        w.writeheader()
        w.writerows(lines)
    lay = {x: sum(i["layout"] == x for i in invs) for x in "ABC"}
    print(f"make_invoices11: {len(invs)} invoices, layouts {lay}, scanned {sum(i['scanned'] for i in invs)},"
          f" line items {len(lines)}, with purchase order {sum(bool(i['po_number']) for i in invs)}")


if __name__ == "__main__":
    main()
