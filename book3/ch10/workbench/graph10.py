"""A small graph runner for chapter 10 (Volume III): nodes, edges, shared state, checkpoints, resume and a human
checkpoint. No framework: about a hundred lines, so that every behaviour in the chapter can be read here.

A graph is a set of named nodes and a routing function per node. A node is a function state -> dict of updates;
the runner merges the updates into the shared state (a JSON-serialisable dict), writes a checkpoint, and asks the
node's router for the next node. A node marked `interrupt` is a human checkpoint: the runner saves the state and
stops with status "paused" until resume() supplies the person's decision. External actions go through an Outbox
that records each action under an idempotency key, so that a node re-run after a crash does not repeat the action.
"""
import copy
import json
import pathlib

END = "__end__"


class Crash(Exception):
    """Raised by a test to simulate a process dying inside a node."""


class Outbox:
    """External side effects (refunds, messages). With idempotency keys, a repeated action is recorded once."""

    def __init__(self, path, idempotent=True):
        self.path = pathlib.Path(path)
        self.idempotent = idempotent
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def done(self):
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def send(self, key, action):
        if self.idempotent and any(r["key"] == key for r in self.done()):
            return "already done"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, **action}) + "\n")
        return "done"


class Graph:
    def __init__(self):
        self.nodes, self.routes, self.interrupts = {}, {}, set()

    def node(self, name, fn, route, interrupt=False):
        """route: a node name, END, or a function state -> node name."""
        self.nodes[name], self.routes[name] = fn, route
        if interrupt:
            self.interrupts.add(name)
        return self

    def next(self, name, state):
        r = self.routes[name]
        return r(state) if callable(r) else r


class Store:
    """Checkpoints as JSON lines, one file per thread: after every node, the full state and the next node."""

    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def file(self, thread):
        return self.folder / f"{thread}.jsonl"

    def save(self, thread, step, done, nxt, state, status):
        with self.file(thread).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "done": done, "next": nxt, "status": status, "state": state}) + "\n")

    def last(self, thread):
        lines = self.file(thread).read_text(encoding="utf-8").splitlines()
        return json.loads(lines[-1]) if lines else None

    def history(self, thread):
        return [json.loads(l) for l in self.file(thread).read_text(encoding="utf-8").splitlines() if l.strip()]


def run(graph, state, start, store, thread, step_limit=20, decision=None, ctx=None):
    """Run from `start` until END, a human checkpoint without a decision, or the step limit (PR-20)."""
    state = copy.deepcopy(state)
    node, step = start, 0
    last = store.last(thread) if store.file(thread).exists() else None
    if last:
        step = last["step"]
    while node != END:
        if step >= step_limit:
            store.save(thread, step, None, node, state, "step limit")
            return state, "step limit"
        if node in graph.interrupts:
            if decision is None:
                store.save(thread, step, None, node, state, "paused")
                return state, "paused"
            state["decision"], decision = decision, None
        updates = graph.nodes[node](state, ctx) or {}
        state.update(updates)
        step += 1
        nxt = graph.next(node, state)
        store.save(thread, step, node, nxt, state, "running" if nxt != END else "done")
        node = nxt
    return state, "done"


def resume(graph, store, thread, decision=None, ctx=None, step_limit=20):
    """Continue a thread from its last checkpoint: the saved state and the node that was due next."""
    last = store.last(thread)
    return run(graph, last["state"], last["next"], store, thread, step_limit, decision, ctx)
