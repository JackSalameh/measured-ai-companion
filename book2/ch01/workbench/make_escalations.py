"""Chapter 1 data: fictional P1 support tickets with an escalation label.

Synthetic, generated from the series generator Rng only (identical on every computer). Nothing in it
describes real customers. What was planted, so that the chapter can measure it:
  * customers repeat: each has a fixed tier, a signup date and an unobserved tendency to escalate;
  * interactions a straight line cannot draw: long tickets from free-tier customers escalate more,
    and so do tickets that arrive at night;
  * a drift: from 1 April 2026 a new sign-in system makes login tickets escalate more often;
  * one illegitimate column, handle_minutes, which is only known after the ticket is closed and
    is longer for escalated tickets.
Run:  python make_escalations.py      -> out/escalations.csv
"""
import csv
import datetime as dt
import math
import pathlib

from mlkit import Rng, shuffled

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out" / "escalations.csv"
SEED, N_CUSTOMERS, START, DAYS = 1101, 400, dt.date(2026, 1, 1), 181
QUEUES, QW = ["billing", "login", "shipping", "other"], [0.32, 0.26, 0.27, 0.15]
COLUMNS = ["ticket_id", "customer", "created", "hour", "channel", "tier", "queue", "words",
           "refund", "account_days", "prior_30d", "handle_minutes", "escalated"]


def make():
    g = Rng(SEED)
    customers = []
    for c in range(N_CUSTOMERS):
        tier = g.weighted(["free", "pro", "team"], [0.5, 0.35, 0.15])
        signup = START - dt.timedelta(days=30 + g.index(1800))
        tendency = g.normal(0.0, 0.6)
        n = g.weighted(list(range(1, 13)), [10, 12, 12, 11, 10, 9, 8, 7, 6, 5, 5, 5])
        customers.append((f"C{c + 1:03d}", tier, signup, tendency, n))
    raw = []
    for cid, tier, signup, tendency, n in customers:
        for _ in range(n):
            day = START + dt.timedelta(days=g.index(DAYS))
            hour = g.weighted(list(range(24)), [1, 1, 1, 1, 1, 1, 2, 4, 8, 10, 10, 10, 9, 9, 10, 10, 9, 8, 6, 4, 3, 2, 2, 1])
            channel = g.weighted(["email", "chat", "phone"], [0.45, 0.35, 0.2] if tier != "team" else [0.35, 0.3, 0.35])
            queue = g.weighted(QUEUES, QW)
            words = max(4, int(round(math.exp(g.normal(3.3, 0.6)))))
            refund = int(queue == "billing" and g.chance(0.35) or g.chance(0.03))
            raw.append([cid, tier, signup, tendency, day, hour, channel, queue, words, refund, g.uniform()])
    raw.sort(key=lambda r: (r[4], r[5], r[0]))
    rows, history = [], {}
    for k, (cid, tier, signup, tendency, day, hour, channel, queue, words, refund, u) in enumerate(raw):
        prior = sum(1 for d in history.get(cid, []) if 0 <= (day - d).days < 30)
        history.setdefault(cid, []).append(day)
        tenure = (START - signup).days       # customer since: days before 1 January 2026, fixed per customer
        z = (-4.6 + 1.6 * (prior >= 2) + 2.2 * refund + 3.0 * (tier == "free" and words > 45)
             + 0.6 * (queue == "billing") + 0.6 * (channel == "phone") - 0.0004 * tenure
             + 2.4 * (hour < 7 or hour >= 21) + 2.6 * (queue == "login" and day >= dt.date(2026, 4, 1))
             + tendency)
        esc = int(u < 1.0 / (1.0 + math.exp(-z)))
        handle = int(round(math.exp(g.normal(4.2 + 0.9 * esc, 0.35))))
        rows.append([f"E{k + 1:04d}", cid, day.isoformat(), hour, channel, tier, queue, words, refund,
                     tenure, prior, handle, esc])
    return rows


def write():
    rows = make()
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = write()
    n_esc = sum(r[-1] for r in rows)
    print(f"{len(rows)} tickets, {len({r[1] for r in rows})} customers, {n_esc} escalated ({n_esc / len(rows):.3f})")
