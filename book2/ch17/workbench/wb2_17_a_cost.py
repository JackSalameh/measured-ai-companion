"""WB2.17-a  Cost model with sensitivity: monthly cost of answering helpdesk questions three ways (people only, an
assistant built in-house with people for escalations, a bought assistant), from named assumptions; a one-at-a-time
sensitivity analysis of the saving the built option makes against people only; and the break-even error rate.

Every number below is an assumption chosen for the exercise and stated as such. The token counts and prices are
hypothetical round figures, not any provider's; put your own in ASSUME and rerun. The one measured input is the
share of correct answers of chapter 14's small local model (20 of 36), used in the last block.
Run: python wb2_17_a_cost.py
"""
ASSUME = {
    "volume": 20000,            # questions per month
    "person_min": 4.0,          # minutes a person spends on one question
    "person_eur_min": 0.60,     # loaded cost of a person's minute (36 euros an hour)
    "auto_share": 0.70,         # share of questions the assistant answers without a person
    "error_rate": 0.10,         # share of automatic answers that are wrong
    "error_eur": 6.00,          # cost of one wrong answer (a person repairs it, goodwill)
    "tok_in": 2500,             # input tokens per model call (prompt and retrieved passages)
    "tok_out": 150,             # output tokens per model call
    "eur_in": 1.00,             # euros per million input tokens (hypothetical)
    "eur_out": 4.00,            # euros per million output tokens (hypothetical)
    "calls": 1.3,               # model calls per question (tool steps, retries)
    "infra_eur": 400.0,         # hosting, monitoring, logs per month
    "build_eur": 2000.0,        # engineering for the built option, amortised per month
    "buy_eur_q": 0.45,          # bought option: price per automatically answered question
    "buy_fee": 1000.0,          # bought option: platform fee per month
    "buy_auto_share": 0.65,     # bought option: share answered without a person
}
LABELS = {"auto_share": "share answered automatically", "error_rate": "error rate of automatic answers",
          "error_eur": "cost of one wrong answer", "person_eur_min": "cost of a person's minute",
          "person_min": "minutes per question", "eur_in": "price of input tokens", "eur_out": "price of output tokens",
          "tok_in": "input tokens per call", "calls": "model calls per question", "build_eur": "engineering per month",
          "infra_eur": "infrastructure per month", "volume": "questions per month", "tok_out": "output tokens per call"}


def human(a):
    return a["volume"] * a["person_min"] * a["person_eur_min"]


def build(a, parts=False):
    v = a["volume"]
    model = v * a["calls"] * (a["tok_in"] * a["eur_in"] + a["tok_out"] * a["eur_out"]) / 1e6
    people = v * (1 - a["auto_share"]) * a["person_min"] * a["person_eur_min"]
    errors = v * a["auto_share"] * a["error_rate"] * a["error_eur"]
    fixed = a["infra_eur"] + a["build_eur"]
    p = {"model calls": model, "people for escalations": people, "wrong answers": errors, "fixed": fixed}
    return p if parts else sum(p.values())


def buy(a):
    v = a["volume"]
    people = v * (1 - a["buy_auto_share"]) * a["person_min"] * a["person_eur_min"]
    errors = v * a["buy_auto_share"] * a["error_rate"] * a["error_eur"]
    return a["buy_fee"] + v * a["buy_auto_share"] * a["buy_eur_q"] + people + errors


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return c - h, c + h


def break_even_error(a):
    """Error rate at which the built option costs as much as people only (linear in the error rate)."""
    b0 = build(dict(a, error_rate=0.0))
    slope = a["volume"] * a["auto_share"] * a["error_eur"]
    return (human(a) - b0) / slope


def main():
    a = ASSUME
    print("WB2.17-a  Cost model (euros per month; all inputs are stated assumptions)")
    print(f"   people only {human(a):,.0f}; built {build(a):,.0f}; bought {buy(a):,.0f}")
    print("   built, by part: " + "; ".join(f"{k} {v:,.0f}" for k, v in build(a, True).items()))
    per_q = build(a, True)["model calls"] / a["volume"]
    print(f"   model cost per question {per_q:.4f} euros ({100 * build(a, True)['model calls'] / build(a):.1f}% of the built total)")
    save = lambda x: human(x) - build(x)  # noqa: E731
    print(f"   saving of the built option against people only: {save(a):,.0f}")
    print("   sensitivity of that saving, each assumption at half and at one and a half times its value:")
    rows = []
    for k in LABELS:
        lo, hi = save(dict(a, **{k: a[k] * 0.5})), save(dict(a, **{k: min(1.0, a[k] * 1.5) if k == "auto_share" else a[k] * 1.5}))
        rows.append((abs(hi - lo), k, lo, hi))
    for sw, k, lo, hi in sorted(rows, reverse=True):
        print(f"      {LABELS[k]:<34} {lo:>9,.0f} to {hi:>9,.0f}  (swing {sw:,.0f})")
    print(f"   break-even error rate (built = people only): {100 * break_even_error(a):.1f}%")
    low = min(min(r[2], r[3]) for r in rows)
    print(f"   smallest saving in the table: {low:,.0f}" + (" (no single change flips the decision)" if low > 0 else " (some change flips the decision)"))
    t20 = build(dict(a, eur_in=20 * a["eur_in"], eur_out=20 * a["eur_out"]), True)["model calls"]
    print(f"   model calls at twenty times the token prices: {t20:,.0f} a month")
    acc = 20 / 36
    lo, hi = wilson(16, 36)
    for share in (a["auto_share"], 1.0):
        m = dict(a, error_rate=1 - acc, auto_share=share)
        print(f"   with chapter 14's measured model (20/36 right, error {100 * (1 - acc):.1f}%, 95% Wilson {100 * lo:.1f}% to"
              f" {100 * hi:.1f}%) answering {100 * share:.0f}% automatically: built {build(m):,.0f} against people only {human(m):,.0f}")


if __name__ == "__main__":
    main()
