"""WB2.15-b  Trace logger: sends the 36 help-centre questions and five refund requests to helpdesk_api, writes one
trace per request to traces15.jsonl, prints one trace as a tree, and summarises the model's latency per answered
request (mean against percentiles) and the tokens and cost per request.

Latencies of the model spans are the ones recorded on the author's PC (chapter 14's run); local spans (retrieval,
tool) are timed on your machine and are not printed, since they change from run to run. The price per token is a
hypothetical round figure chosen for the exercise, not any provider's price.
Run: python wb2_15_b_trace.py
"""
import json
import math
import pathlib

import helpdesk_api as api
import wb2_15_a_contract as ct

HERE = pathlib.Path(__file__).parent
PRICE_IN, PRICE_OUT = 0.50, 1.50          # hypothetical euros per million input and output tokens
REFUNDS = [("T0010", "25.00"), ("T0014", "120.00"), ("T0024", "480.00"), ("T0004", "30.00"), ("T0006", 40.0)]


def percentile(xs, p):
    """Nearest-rank percentile: the smallest value with at least p% of the values at or below it."""
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def collect():
    """Send the requests; returns (traces sorted by id, status-code counts) and writes traces15.jsonl."""
    data = json.loads((api.BOOK / "ch14" / "workbench" / "eval14.json").read_text(encoding="utf-8"))
    srv, a, port = api.serve(0)
    codes = {}
    try:
        for q in data["questions"]:
            code, _ = ct.call(port, "POST", "/v1/answer", {"question": q["question"]})
            codes[code] = codes.get(code, 0) + 1
        for tid, amt in REFUNDS:
            code, _ = ct.call(port, "POST", "/v1/refund-decision", {"ticket_id": tid, "amount": amt})
            codes[code] = codes.get(code, 0) + 1
    finally:
        srv.shutdown()
    traces = sorted(a.traces, key=lambda t: t["trace_id"])
    with open(HERE / "traces15.jsonl", "w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t) + "\n")
    return traces, codes


def main():
    traces, codes = collect()
    print(f"WB2.15-b  Trace logger: {len(traces)} requests, status codes " + ", ".join(f"{k} {v}" for k, v in sorted(codes.items()))
          + "; traces in traces15.jsonl")
    t = traces[4]
    print(f"   one trace, {t['trace_id']}: {t['name']} -> {t['status']}")
    for s in t["spans"]:
        dur = f"{s['duration_ms']:.0f} ms (recorded)" if s["clock"] == "recorded" else "local, measured on this machine"
        attrs = ", ".join(f"{k}={v}" for k, v in s["attributes"].items() if k != "retrieved")
        print(f"      span {s['name']}: {dur}; {attrs}")
    lat = [s["duration_ms"] for t in traces for s in t["spans"] if s["clock"] == "recorded"]
    mean = sum(lat) / len(lat)
    print(f"   model latency over {len(lat)} answered requests (ms): mean {mean:.0f}; p50 {percentile(lat, 50):.0f};"
          f" p90 {percentile(lat, 90):.0f}; p95 {percentile(lat, 95):.0f}; p99 {percentile(lat, 99):.0f}; max {max(lat):.0f};"
          f" min {min(lat):.0f}; requests slower than the mean {sum(x > mean for x in lat)}")
    tin = [s["attributes"]["gen_ai.usage.input_tokens"] for t in traces for s in t["spans"] if s["clock"] == "recorded"]
    tout = [s["attributes"]["gen_ai.usage.output_tokens"] for t in traces for s in t["spans"] if s["clock"] == "recorded"]
    cost = [(i * PRICE_IN + o * PRICE_OUT) / 1e6 for i, o in zip(tin, tout)]
    print(f"   tokens per answered request: input mean {sum(tin) / len(tin):.0f} (max {max(tin)}), output mean {sum(tout) / len(tout):.1f}"
          f" (max {max(tout)}); at {PRICE_IN} and {PRICE_OUT} euros per million: {1000 * sum(cost) / len(cost):.4f} euros per thousand requests"
          f" on average, {1000 * max(cost):.4f} for the most expensive")
    dec = [s["attributes"]["decision"] for t in traces for s in t["spans"] if s["name"].startswith("execute_tool")]
    print("   refund decisions: " + ", ".join(f"{tid} {amt} -> {d}" for (tid, amt), d in zip(REFUNDS, dec)))


if __name__ == "__main__":
    main()
