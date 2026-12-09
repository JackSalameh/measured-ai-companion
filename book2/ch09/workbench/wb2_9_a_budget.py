"""WB2.9-a Context budget planner: what goes into a window of fixed size, and what is dropped.

The P1 Helpdesk Assistant answers a customer inside a window of 2,048 tokens, of which 300 are reserved
for the answer. Five components compete for the rest, in a fixed priority:
  1. instructions (system message), 2. the tool definition of p1_tools, 3. the current message  -- never dropped;
  4. the conversation so far (40 earlier customer messages of one synthetic customer, seed 9201)            -- newest first;
  5. retrieved tickets: the 40 tickets sharing most words with the current message (its own ticket excluded)             -- best first.
Tokens are counted with Volume I's BPE tokenizer (300 merges learned on the tickets; ex8_tokens.py);
another tokenizer gives other counts, so a real budget uses the model's own tokenizer.

Two policies for the history are compared:
  truncate  keep the newest turns that fit, drop the rest;
  compact   keep the newest 4 turns verbatim and replace all older turns by one summary line listing the
            topics (first four words of each older customer turn) and every order or parcel number in them.
What is lost is measured by two counts over the older history: the order and parcel numbers that remain
visible in the window, and the older customer turns kept word for word.
"""
import collections
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VOL1 = next(q / s for q in HERE.parents for s in ("books/book1-foundations", "book1") if (q / s).is_dir())  # Volume I, in the book repository or the companion
sys.path.insert(0, str(VOL1 / "ch08" / "workbench"))
import ex8_tokens as bpe  # noqa: E402
import p1_tools  # noqa: E402
import wb2_9_b_validate as wv  # noqa: E402

WINDOW, RESERVE, N_TURNS, N_RETRIEVE, KEEP_RECENT = 2048, 300, 40, 40, 4
INSTRUCTIONS = ("You are the helpdesk assistant of an online shop. Answer the customer's current message in at most three "
                "sentences. Use only facts from the conversation, the retrieved tickets and tool results; if a fact is "
                "missing, say so and ask for it. Never invent an order number, a date or a refund amount. When the "
                "customer names a ticket such as T0123, call lookup_ticket before answering. Route the request to one "
                "queue: billing, shipping, login or other, and state the queue in your answer.")
MERGES = bpe.learn(bpe.word_counts())
_cache = {}


def tokens(text):
    """Token count with the Volume I BPE: words split by merges, each digit and punctuation mark one token."""
    n = 0
    for piece in re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]", text):
        if piece.isalpha():
            if piece.lower() not in _cache:
                _cache[piece.lower()] = len(bpe.tokenize(piece, MERGES))
            n += _cache[piece.lower()]
        else:
            n += 1
    return n


def scenario():
    rows = wv.load()
    hist_src = wv.sample(rows, N_TURNS + 1, 9201)
    current = hist_src[-1]["text"]
    history = []
    for r in hist_src[:-1]:
        history.append(("customer", r["text"]))
        history.append(("assistant", f"Noted: a {r['queue']} request. I have passed it on."))
    words = set(re.findall(r"[a-z]+", current.lower()))
    pool = [r for r in rows if r["ticket_id"] != hist_src[-1]["ticket_id"]]   # not the current message's own ticket
    scored = sorted(pool, key=lambda r: (-len(words & set(re.findall(r"[a-z]+", r["text"].lower()))), r["ticket_id"]))
    retrieved = [f"{r['ticket_id']} | {r['text']} | {r['queue']}" for r in scored[:N_RETRIEVE]]
    return current, history, retrieved


def turns_text(turns):
    return [f"{who}: {text}" for who, text in turns]


def fit(budget, items):
    kept, used = [], 0
    for it in items:
        t = tokens(it)
        if used + t > budget:
            break
        kept.append(it)
        used += t
    return kept, used


def plan(policy):
    current, history, retrieved = scenario()
    fixed = {"instructions": tokens(INSTRUCTIONS), "tool definition": tokens(p1_tools.describe()),
             "current message": tokens(current)}
    avail = WINDOW - RESERVE - sum(fixed.values())
    lines = turns_text(history)
    if policy == "compact":
        older = history[:-2 * KEEP_RECENT]
        cust = [t for who, t in older if who == "customer"]
        topics = "; ".join(" ".join(t.split()[:4]) for t in cust)
        refs = sorted({m for t in cust for m in re.findall(r"\b\d{4}\b", t)})
        summary = f"summary of {len(older)} earlier turns: topics {topics}. Numbers mentioned: {', '.join(refs) or 'none'}."
        lines = [summary] + turns_text(history[-2 * KEEP_RECENT:])
    # newest first, but the summary (if any) is kept as long as the recent turns fit
    kept_rev, used_h = fit(avail, list(reversed(lines)) if policy == "truncate" else [lines[0]] + list(reversed(lines[1:])))
    kept_hist = kept_rev
    rest = avail - used_h
    kept_ret, used_r = fit(rest, retrieved)
    older_cust = [t for who, t in history[:-2 * KEEP_RECENT] if who == "customer"]
    older_refs = {m for t in older_cust for m in re.findall(r"\b\d{4}\b", t)}
    visible = " ".join(kept_hist)
    refs_kept = sum(r in visible for r in older_refs)
    # older customer turns kept word for word, counted by position (many ticket texts repeat, so text matching would overcount)
    if policy == "truncate":
        n_lines = len(lines)
        kept_idx = range(n_lines - len(kept_hist), n_lines)
        turns_kept = sum(1 for i in kept_idx if i < n_lines - 2 * KEEP_RECENT and i % 2 == 0)
    else:
        turns_kept = 0   # the summary keeps only the first four words of each older customer turn
    return {"fixed": fixed, "avail": avail, "history_lines": len(lines), "history_kept": len(kept_hist), "history_tokens": used_h,
            "history_total": sum(tokens(x) for x in lines), "retrieved_kept": len(kept_ret), "retrieved_tokens": used_r,
            "retrieved_total": sum(tokens(x) for x in retrieved), "older_refs": len(older_refs), "refs_kept": refs_kept,
            "older_turns": len(older_cust), "turns_kept": turns_kept, "free": rest - used_r}


def main():
    print(f"WB2.9-a  Context budget planner: window {WINDOW:,} tokens, {RESERVE} reserved for the answer (Volume I BPE counts)")
    for policy in ("truncate", "compact"):
        p = plan(policy)
        print(f"policy: {policy}")
        for k, v in p["fixed"].items():
            print(f"   {k:<17} {v:>5} tokens (always kept)")
        print(f"   left for history and retrieval: {p['avail']:,}")
        print(f"   history          {p['history_tokens']:>5} tokens: {p['history_kept']} of {p['history_lines']} lines kept "
              f"(all lines would take {p['history_total']:,})")
        print(f"   retrieved        {p['retrieved_tokens']:>5} tokens: {p['retrieved_kept']} of {N_RETRIEVE} tickets kept "
              f"(all would take {p['retrieved_total']:,})")
        print(f"   unused           {p['free']:>5} tokens")
        print(f"   older history (all but the newest {KEEP_RECENT} exchanges): order or parcel numbers still visible "
              f"{p['refs_kept']} of {p['older_refs']}; older customer turns kept word for word {p['turns_kept']} of {p['older_turns']}")
    print(f"tool definition as sent: {json.dumps(p1_tools.LOOKUP_TICKET)[:60]}...")


if __name__ == "__main__":
    main()
