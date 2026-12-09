"""WB2.16-c  Timeouts, retries and a fallback, in a simulation (no model, no network).

A dependency (the model server) is down from t = 10.0 s to t = 14.0 s and answers every call with an error after
0.05 s. Outside that window a call answers after 0.8 s, except that 5% of calls hang and are abandoned at the client's
timeout of 2.0 s. 200 requests arrive evenly between t = 9.0 s and t = 13.0 s. Four client policies, each with a total time budget of 8.0 s per request:
  P1 no retry;
  P2 up to 3 retries at once;
  P3 up to 3 retries with exponential backoff and full jitter (wait uniform in [0, 1.0 * 2^k] s before retry k+1);
  P4 P3 plus a fallback: when the budget or the retries run out, the user gets "a person will reply" at once.
Reported: requests answered by the model, answered at all, calls made (the load on the dependency), and the p95 of
the user's wait. Seeded; a simulation, not a measurement.
Run: python wb2_16_c_reliability.py
"""
import math
import random

DOWN = (10.0, 14.0)
P_FAIL, SERVICE, TIMEOUT, BUDGET = 0.05, 0.8, 2.0, 8.0


def p95(xs):
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def requests(policy, seed=1600, n=200):
    """One tuple per request: (answered by the model, answered at all, calls made, user's wait in s, call times)."""
    rng = random.Random(seed)
    out = []
    for j in range(n):
        t0 = 9.0 + 4.0 * j / n
        t, k, answered, calls = t0, 0, False, []
        while True:
            calls.append(t)
            if DOWN[0] <= t < DOWN[1]:
                t += 0.05                        # fast error reply
                failed = True
            else:
                failed = rng.random() < P_FAIL   # the call hangs; the client gives up at its timeout
                t += TIMEOUT if failed else SERVICE
            if not failed and t - t0 <= BUDGET:
                answered = True
                break
            if policy == "P1" or k == 3 or t - t0 >= BUDGET:
                break
            if policy in ("P3", "P4"):
                t += rng.uniform(0, 1.0 * 2 ** k)
            k += 1
            if t - t0 >= BUDGET:
                break
        out.append((answered, answered or policy == "P4", len(calls), (t - t0) if answered else min(t - t0, BUDGET), calls))
    return out


def simulate(policy, seed=1600, n=200):
    r = requests(policy, seed, n)
    return sum(x[0] for x in r), sum(x[1] for x in r), sum(x[2] for x in r), p95([x[3] for x in r])


def main():
    print("WB2.16-c  Reliability (simulation): dependency down 10.0 to 14.0 s, 200 requests from 9.0 to 13.0 s")
    for pol, name in (("P1", "no retry"), ("P2", "3 retries at once"), ("P3", "3 retries, backoff with full jitter"),
                      ("P4", "P3 + fallback to a person")):
        m, a, c, w = simulate(pol)
        print(f"   {pol} {name:<36} answered by the model {m}/200; answered {a}/200; calls {c};"
              f" p95 wait {w:.1f} s")


if __name__ == "__main__":
    main()
