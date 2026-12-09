"""ex9_cache_cost: what caching a repeated prompt prefix saves, from the dated price table of Volume I.

The P1 assistant sends the same prefix (instructions and tool definition, wb2_9_a_budget.py) with every
request. Prices and minimum cacheable lengths are those of Volume I's table prices_2026-11-22.csv (read
22-23 Nov 2026; ledger L-275, L-317); they change, so the program reads the file rather than printing
remembered numbers. Token counts differ between tokenizers: the prefix is given here in each of two sizes,
the BPE count of chapter 9's planner and a longer prefix of 2,000 tokens.

For each row: is the prefix long enough to be cached; the input cost of 1,000 requests with and without
caching (prefix plus 800 other input tokens per request; output not included); and, where a write premium
is documented (Anthropic: 1.25 times the input price for a 5-minute cache write, L-317), the number of
requests within the cache lifetime from which caching pays: k > 1 + (w - 1)/(1 - r), with w the write
multiplier and r the cached-to-input price ratio. Rows without a documented write premium are computed
with w = 1; check the provider's page before relying on that. The cached cost assumes that one cache write
serves all 1,000 requests, which holds only if they arrive within the cache's lifetime.
"""
import csv
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VOL1 = next(q / s for q in HERE.parents for s in ("books/book1-foundations", "book1") if (q / s).is_dir())  # Volume I, in the book repository or the companion
PRICES = VOL1 / "ch09" / "workbench" / "prices_2026-11-22.csv"
OTHER, REQUESTS = 800, 1000
WRITE = {"Anthropic": 1.25}


def main():
    import wb2_9_a_budget as wb
    import p1_tools
    prefix_bpe = wb.tokens(wb.INSTRUCTIONS) + wb.tokens(p1_tools.describe())
    rows = list(csv.DictReader(PRICES.open(encoding="utf-8")))
    print(f"ex9_cache_cost  Caching a repeated prefix; prices as of {rows[0]['as_of']} (Volume I table); {REQUESTS:,} requests,"
          f" {OTHER} other input tokens each")
    for prefix in (prefix_bpe, 2000):
        print(f"prefix of {prefix:,} tokens")
        for r in rows:
            p, c = float(r["input_per_m"]), float(r["cached_input_per_m"])
            minimum = int(r["min_cacheable_tokens"]) if r["min_cacheable_tokens"] else 0
            ok = prefix >= minimum
            w = WRITE.get(r["provider"], 1.0)
            plain = REQUESTS * (prefix + OTHER) * p / 1e6
            cached = (prefix * p * w + (REQUESTS - 1) * prefix * c + REQUESTS * OTHER * p) / 1e6 if ok else plain
            be = 1 + (w - 1) / (1 - c / p)
            print(f"   {r['provider']:<11} minimum {minimum if minimum else 'none stated':>11}  cached: {'yes' if ok else 'no ':<3}"
                  f"  input cost {plain:6.2f} -> {cached:6.2f} USD ({100 * (1 - cached / plain):4.1f}% less)"
                  f"  r = {c / p:.3f}" + (f", w = {w:.2f}: pays if k > {be:.2f}, so from {math.floor(be) + 1} requests" if w > 1 else ""))


if __name__ == "__main__":
    main()
