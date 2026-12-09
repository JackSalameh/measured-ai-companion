"""WB2.15-a  Minimal API with contract tests: starts helpdesk_api on a free local port and sends it one request per
row of the contract below, checking the status code and the shape of every response. Run: python wb2_15_a_contract.py
"""
import json
import urllib.error
import urllib.request

import helpdesk_api as api

CASES = [
    ("health", "GET", "/health", None, 200, {"status", "version"}),
    ("refund within the automatic limit", "POST", "/v1/refund-decision", {"ticket_id": "T0006", "amount": 40.0}, 200, {"decision", "reason", "trace_id"}),
    ("second refund on the same ticket", "POST", "/v1/refund-decision", {"ticket_id": "T0006", "amount": 10}, 200, {"decision", "reason", "trace_id"}),
    ("refund above the limit", "POST", "/v1/refund-decision", {"ticket_id": "T0024", "amount": "480.00"}, 200, {"decision", "reason", "trace_id"}),
    ("answer a recorded question", "POST", "/v1/answer", {"question": "What does next-day shipping cost?"}, 200, {"answer", "passages", "trace_id"}),
    ("answer a question not recorded", "POST", "/v1/answer", {"question": "Do you deliver on Sundays?"}, 503, {"error", "trace_id"}),
    ("body is not JSON", "POST", "/v1/answer", b"question=hello", 400, {"error"}),
    ("body is a list", "POST", "/v1/answer", ["hello"], 400, {"error"}),
    ("missing field", "POST", "/v1/refund-decision", {"ticket_id": "T0006"}, 422, {"error", "fields"}),
    ("wrong type", "POST", "/v1/refund-decision", {"ticket_id": 6, "amount": 40}, 422, {"error", "fields"}),
    ("boolean is not an amount", "POST", "/v1/refund-decision", {"ticket_id": "T0006", "amount": True}, 422, {"error", "fields"}),
    ("unexpected field", "POST", "/v1/answer", {"question": "Hi", "debug": True}, 422, {"error", "fields"}),
    ("empty question", "POST", "/v1/answer", {"question": "  "}, 422, {"error", "fields"}),
    ("unknown path", "POST", "/v1/delete-account", {"ticket_id": "T0022"}, 404, {"error"}),
    ("wrong method", "GET", "/v1/answer", None, 405, {"error"}),
]


def call(port, method, path, body):
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def run():
    srv, a, port = api.serve(0)
    rows = []
    try:
        for name, method, path, body, code, keys in CASES:
            got, obj = call(port, method, path, body)
            ok = got == code and set(obj) == keys
            detail = obj.get("decision") or obj.get("error") or obj.get("status") or obj.get("answer", "")[:40]
            if "fields" in obj:
                detail += ": " + "; ".join(obj["fields"])
            rows.append((name, code, got, ok, detail))
    finally:
        srv.shutdown()
    return rows, a


def main():
    rows, a = run()
    print(f"WB2.15-a  Contract tests of {api.VERSION}: {len(rows)} cases")
    for name, code, got, ok, detail in rows:
        print(f"   {'pass' if ok else 'FAIL'}  {name:<34} expected {code}, got {got}: {detail}")
    print(f"   {sum(r[3] for r in rows)}/{len(rows)} cases pass; traces written {len(a.traces)}")


if __name__ == "__main__":
    main()
