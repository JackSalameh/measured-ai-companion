"""helpdesk_api: the helpdesk assistant behind a small HTTP interface (standard library only, plus NumPy for retrieval).

Endpoints (JSON in, JSON out):
  GET  /health                 -> {"status": "ok", "version": ...}
  POST /v1/refund-decision     {"ticket_id": str, "amount": number|str}   -> {"decision": str, "reason": str, "trace_id": str}
  POST /v1/answer              {"question": str}                           -> {"answer": str, "passages": [str], "trace_id": str}
Errors: 400 body is not JSON or not an object; 422 the body breaks the request schema (the response lists the fields);
404 unknown path; 405 wrong method; 503 the model has no answer (replay mode, question not recorded).

Every answer and refund request writes one trace: a list of spans (retrieval and the model call, or the tool call),
with attributes named after the OpenTelemetry GenAI conventions (status: Development). The model is replayed from
chapter 14's recorded run: its answer, its token counts and its latency as measured on the author's PC; local spans are
timed with the machine's clock.
Run as a server: python helpdesk_api.py --port 8015     (Ctrl+C to stop; --host 0.0.0.0 inside a container)
"""
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).parent
BOOK = HERE.parents[1]
for p in ("ch10", "ch13", "ch12"):
    sys.path.insert(0, str(BOOK / p / "workbench"))
import rag10  # noqa: E402
import spec13  # noqa: E402

VERSION = "helpdesk-api 1.0 (book 2, chapter 15)"
MODEL = "qwen2.5-0.5b-instruct-q4_k_m (replayed)"
SCHEMAS = {
    "/v1/refund-decision": {"ticket_id": (str,), "amount": (int, float, str)},
    "/v1/answer": {"question": (str,)},
}
MAX_QUESTION = 500


def load_tickets():
    import csv
    with open(BOOK / "ch12" / "workbench" / "tickets12.csv", encoding="utf-8", newline="") as fh:
        return {r["ticket_id"]: {"queue": r["queue"]} for r in csv.DictReader(fh)}


class Assistant:
    """Retrieval, replayed model and the refund tool, with a trace per request."""

    def __init__(self):
        data = json.loads((BOOK / "ch14" / "workbench" / "eval14.json").read_text(encoding="utf-8"))
        self.chunks = data["chunks"]
        texts = [c["text"] for c in self.chunks]
        self.bm25, self.lsa = rag10.BM25(texts), rag10.LSA(texts, rank=40)
        qid = {q["question"]: q["qid"] for q in data["questions"]}
        rec = [json.loads(x) for x in (BOOK / "ch14" / "workbench" / "expected" / "recorded" / "run14_answer.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        by = {r["qid"]: r for r in rec}
        self.replay = {q: by[i] for q, i in qid.items() if i in by}
        self.tickets = load_tickets()
        self.refunded = {}
        self.traces = []
        self.lock = threading.Lock()
        self.n = 0

    def _ids(self):
        with self.lock:
            self.n += 1
            return f"t{self.n:05d}"

    def retrieve(self, question, k=3):
        r1 = rag10.ranking(self.bm25.score(question))
        r2 = rag10.ranking(self.lsa.score(question))
        fused = rag10.rrf([r1, r2])
        return [self.chunks[i]["id"] for i in fused[:k]]

    def answer(self, question):
        tid = self._ids()
        spans = []
        t0 = time.perf_counter()
        ids = self.retrieve(question)
        t1 = time.perf_counter()
        spans.append({"name": "retrieval help-centre", "attributes": {"gen_ai.operation.name": "retrieval", "gen_ai.data_source.id": "help-centre",
                      "retrieved": ids}, "duration_ms": (t1 - t0) * 1000, "clock": "local"})
        rec = self.replay.get(question)
        if rec is None or rec["context"] != ids:
            spans.append({"name": f"chat {MODEL}", "attributes": {"gen_ai.operation.name": "chat", "gen_ai.request.model": MODEL,
                          "error.type": "replay_miss"}, "duration_ms": 0.0, "clock": "recorded"})
            self._save(tid, "POST /v1/answer", 503, spans)
            return 503, {"error": "model unavailable: no recorded answer for this question and context (replay mode)", "trace_id": tid}
        spans.append({"name": f"chat {MODEL}", "attributes": {"gen_ai.operation.name": "chat", "gen_ai.request.model": MODEL,
                      "gen_ai.usage.input_tokens": rec["prompt_tokens"], "gen_ai.usage.output_tokens": rec["completion_tokens"]},
                      "duration_ms": rec["latency_s"] * 1000, "clock": "recorded"})
        self._save(tid, "POST /v1/answer", 200, spans)
        return 200, {"answer": rec["text"], "passages": ids, "trace_id": tid}

    def refund(self, ticket_id, amount):
        tid = self._ids()
        t0 = time.perf_counter()
        decision, reason = spec13.reference(ticket_id, amount, self.tickets, self.refunded)
        if decision == "auto":
            self.refunded[ticket_id] = float(amount)
        t1 = time.perf_counter()
        spans = [{"name": "execute_tool decide_refund", "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "decide_refund",
                  "decision": decision}, "duration_ms": (t1 - t0) * 1000, "clock": "local"}]
        self._save(tid, "POST /v1/refund-decision", 200, spans)
        return 200, {"decision": decision, "reason": reason, "trace_id": tid}

    def _save(self, tid, name, status, spans):
        with self.lock:
            self.traces.append({"trace_id": tid, "name": name, "status": status, "spans": spans})


def check(path, body):
    """The request schema: exactly the listed fields, each of an allowed type. Returns a list of field errors."""
    schema = SCHEMAS[path]
    errs = [f"missing field: {k}" for k in schema if k not in body]
    errs += [f"unexpected field: {k}" for k in body if k not in schema]
    for k, types in schema.items():
        if k in body and (not isinstance(body[k], types) or isinstance(body[k], bool)):
            errs.append(f"wrong type: {k}")
    if path == "/v1/answer" and isinstance(body.get("question"), str) and not 1 <= len(body["question"].strip()) <= MAX_QUESTION:
        errs.append(f"question must have 1 to {MAX_QUESTION} characters")
    return errs


def make_handler(assistant):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, obj, allow=None):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            if allow:                                    # RFC 9110: a 405 response must say which methods are allowed
                self.send_header("Allow", allow)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, {"status": "ok", "version": VERSION})
            if self.path in SCHEMAS:
                return self.send(405, {"error": "use POST"}, allow="POST")
            return self.send(404, {"error": "unknown path"})

        def do_POST(self):
            if self.path not in SCHEMAS:
                if self.path == "/health":
                    return self.send(405, {"error": "use GET"}, allow="GET")
                return self.send(404, {"error": "unknown path"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
            except (ValueError, UnicodeDecodeError):
                return self.send(400, {"error": "body is not JSON"})
            if not isinstance(body, dict):
                return self.send(400, {"error": "body must be a JSON object"})
            errs = check(self.path, body)
            if errs:
                return self.send(422, {"error": "request does not match the schema", "fields": errs})
            if self.path == "/v1/answer":
                return self.send(*assistant.answer(body["question"]))
            return self.send(*assistant.refund(body["ticket_id"], body["amount"]))

    return Handler


def serve(port=0, host="127.0.0.1"):
    """Start the server in a background thread; returns (server, assistant, port). The default host accepts
    connections from this machine only; a container needs 0.0.0.0 so that the published port reaches it."""
    a = Assistant()
    srv = ThreadingHTTPServer((host, port), make_handler(a))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, a, srv.server_address[1]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run the chapter 15 helpdesk API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8015)
    arg = ap.parse_args()
    s, _, port = serve(arg.port, arg.host)
    print(f"{VERSION} on http://{arg.host}:{port}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.shutdown()
