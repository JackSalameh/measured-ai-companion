"""Export the recorded model spans of the trace logger for the MATLAB check (wb2_15_check.m).
Writes expected/spans15.csv (trace_id, latency_ms, input_tokens, output_tokens).
Run: python export15.py"""
import csv
import pathlib

import wb2_15_b_trace as tr

HERE = pathlib.Path(__file__).parent


def main():
    traces, _ = tr.collect()
    n = 0
    with open(HERE / "expected" / "spans15.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["trace_id", "latency_ms", "input_tokens", "output_tokens"])
        for t in traces:
            for s in t["spans"]:
                if s["clock"] == "recorded":
                    a = s["attributes"]
                    w.writerow([t["trace_id"], f"{s['duration_ms']:.0f}", a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]])
                    n += 1
    print(f"export15: {n} model spans from {len(traces)} traces")


if __name__ == "__main__":
    main()
