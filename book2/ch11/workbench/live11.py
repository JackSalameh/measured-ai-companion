"""live11: the recorded model extraction of chapter 11 (author's PC, local llama.cpp server; standard library only).

  python live11.py http://127.0.0.1:8080 out.jsonl
For every invoice, the plain text and the layout text are each sent once with the same prompt; the server enforces
a JSON schema with the seven fields (strings or null). Temperature 0, seed 1100, at most 160 answer tokens.
"""
import json
import pathlib
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).parent
FIELDS = ["invoice_no", "date", "supplier", "net", "vat", "total", "po_number"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": FIELDS,
          "properties": {f: {"type": ["string", "null"]} for f in FIELDS}}
PROMPT = ("Extract the fields of this supplier invoice. Copy each value exactly as it is written in the invoice; use "
          "null when a field is not present. Fields: invoice_no (the invoice number), date (the invoice date), supplier "
          "(the company that issued the invoice), net (the net amount), vat (the VAT amount), total (the total amount), "
          "po_number (the purchase order number).\n\nInvoice:\n{text}")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as f:
        return json.load(f), time.time() - t


def main(root, out):
    root = root.rstrip("/")
    for _ in range(120):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    files = sorted(p.stem for p in (HERE / "text_layout").glob("INV-*.txt"))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out, "w", encoding="utf-8") as fo:
        for name in files:
            for mode in ("plain", "layout"):
                text = (HERE / f"text_{mode}" / f"{name}.txt").read_text(encoding="utf-8")
                body = {"model": "local", "temperature": 0, "seed": 1100, "max_tokens": 160,
                        "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": SCHEMA}},
                        "messages": [{"role": "user", "content": PROMPT.format(text=text)}]}
                resp, lat = post(root + "/v1/chat/completions", body)
                fo.write(json.dumps({"file": name, "mode": mode, "text": resp["choices"][0]["message"]["content"],
                                     "finish": resp["choices"][0].get("finish_reason"), "latency_s": round(lat, 3),
                                     "when": stamp}) + "\n")
                fo.flush()
    print(f"live11: {2 * len(files)} answers written to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
