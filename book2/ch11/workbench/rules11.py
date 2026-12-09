"""rules11: a rule-based invoice extractor, the field normalisation and the validation rules of chapter 11.

extract(text, mode)  fields and line items from the text of one invoice; mode "plain" or "layout" tells the
                     extractor where a value sits relative to its label (same line, or the next non-empty line)
normalise(field, v)  the canonical form used to compare with the truth: ISO dates, amounts with two decimals
validate(rec)        rules that need no ground truth (Volume I, C-B1-14-04): net + VAT = total, VAT = 20% of net,
                     the line amounts add up to net, a valid date, an invoice number of the form XX-0000
"""
import datetime
import re

FIELDS = ["invoice_no", "date", "supplier", "net", "vat", "total", "po_number"]
LABELS = {"net": r"Net", "vat": r"VAT 20%", "total": r"Total EUR"}
AMOUNT = r"-?[\dOolSB][\dOolSB.,]*"


def parse_amount(s):
    """'1,234.56' or '1.234,56' -> '1234.56'; None if it is not a well-formed amount."""
    if s is None:
        return None
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})*\.\d{2}", s) or re.fullmatch(r"\d+\.\d{2}", s):
        return f"{float(s.replace(',', '')):.2f}"
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})*,\d{2}", s):
        return f"{float(s.replace('.', '').replace(',', '.')):.2f}"
    return None


def parse_date(s):
    if s is None:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


NO_VALUE = ("null", "none", "n/a")   # written as text by the model for an absent value; scored as empty


def normalise(field, v):
    if v in (None, "") or str(v).strip().lower() in NO_VALUE:
        return ""
    if field in ("net", "vat", "total"):
        return parse_amount(v) or f"?{v}"
    if field == "date":
        return parse_date(v) or f"?{v}"
    return str(v).strip()


def _after_label(lines, label, mode):
    for i, ln in enumerate(lines):
        m = re.search(rf"{label}\s*:?\s*(\S.*)?$", ln)
        if not m:
            continue
        rest = (m.group(1) or "").strip()
        if mode == "layout" and rest:
            return rest.split()[-1] if label in LABELS.values() else rest.split("  ")[0].strip()
        for nxt in lines[i + 1:]:
            if nxt.strip():
                return nxt.strip()
    return None


def extract(text, mode):
    lines = [ln.rstrip() for ln in text.splitlines()]
    rec = {}
    m = re.search(r"\b[A-Z]{2}-\d{4}\b", text)
    rec["invoice_no"] = m.group(0) if m else None
    m = re.search(r"\b(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})\b", text)
    rec["date"] = m.group(1) if m else None
    rec["supplier"] = next((ln.strip().split("  ")[0] for ln in lines if ln.strip()), None)
    for f, lab in LABELS.items():
        rec[f] = _after_label(lines, re.escape(lab).replace(r"\ ", " "), mode)
    m = re.search(r"\bPO-\d{3}\b", text)
    rec["po_number"] = m.group(0) if m else None
    rec["items"] = items(lines, mode)
    return rec


def items(lines, mode):
    """Line items between the table header and the Net line; in plain mode each cell is on its own line."""
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Description"))
        end = next(i for i, ln in enumerate(lines) if i > start and re.match(r"\s*Net\b", ln))
    except StopIteration:
        return []
    body = [ln for ln in lines[start + 1:end] if ln.strip()]
    rows = []
    if mode == "layout":
        for ln in body:
            cells = [c.strip() for c in re.split(r"\s{2,}", ln.strip())]
            if len(cells) == 4:
                rows.append(tuple(cells))
    else:
        body = body[3:] if body[:3] == ["Qty", "Unit price", "Amount"] else body
        for j in range(0, len(body) - 3, 4):
            rows.append(tuple(c.strip() for c in body[j:j + 4]))
    return rows


def validate(rec):
    """Names of the rules the record breaks (an empty list means it passes all of them)."""
    bad = []
    net, vat, total = (parse_amount(rec.get(f)) for f in ("net", "vat", "total"))
    if None in (net, vat, total):
        bad.append("amount format")
    else:
        n, v, t = float(net), float(vat), float(total)
        if abs(n + v - t) > 0.005:
            bad.append("net + VAT = total")
        if abs(round(0.2 * n, 2) - v) > 0.005:
            bad.append("VAT = 20% of net")
        amts = [parse_amount(r[3]) for r in rec.get("items", [])]
        if not amts or None in amts or abs(sum(float(a) for a in amts) - n) > 0.005:
            bad.append("lines add up to net")
    if parse_date(rec.get("date")) is None:
        bad.append("date")
    if not re.fullmatch(r"[A-Z]{2}-\d{4}", rec.get("invoice_no") or ""):
        bad.append("invoice number")
    return bad
