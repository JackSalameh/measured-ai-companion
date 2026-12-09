"""WB2.1-b  Split chooser

Part 1. The same two pipelines (logistic regression; random forest) scored by four kinds of 5-fold
cross-validation on the escalation tickets: random, stratified, grouped by customer, and time-ordered
(expanding window). For each, the mean and SD of balanced accuracy across folds, and how many test
tickets come from a customer who also appears in that fold's training part.
Part 2. Accuracy and balanced accuracy when one class is rare: the "never escalates" baseline and
logistic regression with the threshold at 0.5 and at the training share of escalations.
Part 3. How steady is the estimate? One 80/20 split and one 5-fold cross-validation, each repeated
with 20 different seeds; the spread of the 20 estimates is compared.
Run:  python wb2_1_b_split_chooser.py
"""
import numpy as np

import escalations as es
import mlkit as mk

SEED = 2102
K = 5
MODELS = {
    "logistic": lambda: mk.Pipeline(mk.Scaler(), mk.Logistic()),
    "forest": lambda: mk.Forest(n_trees=50, max_depth=12, min_leaf=1, seed=SEED),
}


def schemes(y, groups, days):      # days: the time order (hours since 1 January)
    return {
        "random": mk.kfold(len(y), K, SEED),
        "stratified": mk.stratified_kfold(y, K, SEED),
        "grouped (customer)": mk.group_kfold(groups, K, SEED),
        "time-ordered": mk.time_splits(days, K),
    }


def shared_customers(splits, groups):
    """Share of test rows whose customer also has a ticket in the training part (pooled over folds)."""
    shared = total = 0
    for tr, te in splits:
        seen = set(groups[tr].tolist())
        shared += sum(g in seen for g in groups[te].tolist())
        total += len(te)
    return shared / total


def holdout(X, y, seed):
    order = mk.shuffled(range(len(y)), mk.Rng(seed))
    cut = int(0.8 * len(y))
    tr, te = np.array(sorted(order[:cut])), np.array(sorted(order[cut:]))
    return mk.cross_validate(MODELS["logistic"], X, y, [(tr, te)])[0]["bal"]


def steadiness(X, y, reps=20):
    one = [holdout(X, y, SEED + 1000 + r) for r in range(reps)]
    cv = [mk.mean_sd([f["bal"] for f in mk.cross_validate(MODELS["logistic"], X, y, mk.kfold(len(y), K, SEED + 1000 + r))])[0]
          for r in range(reps)]
    return one, cv


def main():
    X, y, names, groups, days = es.load()
    print(f"WB2.1-b Split chooser: {len(y)} tickets, {len(set(groups.tolist()))} customers, "
          f"{int(y.sum())} escalated ({y.mean():.3f})")
    print(f"Part 1. Balanced accuracy, mean ± SD over {K} folds")
    print(f"  {'split':<22}{'logistic':>16}{'forest':>16}{'shared customers':>19}")
    for name, splits in schemes(y, groups, days).items():
        cells = [mk.summary(mk.cross_validate(m, X, y, splits), "bal") for m in MODELS.values()]
        print(f"  {name:<22}{cells[0]:>16}{cells[1]:>16}{shared_customers(splits, groups):>19.3f}")
    acc = X[:, names.index("account_days")]
    owners = {}
    for a_, g_ in zip(acc.tolist(), groups.tolist()):
        owners.setdefault(a_, set()).add(g_)
    ident = sum(len(owners[a_]) == 1 for a_ in acc.tolist()) / len(acc)
    print(f"  tickets whose account_days value belongs to one customer only: {ident:.3f}")
    print("  time-ordered folds in detail (logistic): training rows, test days (0 = 1 January), balanced accuracy")
    for (tr, te), f in zip(mk.time_splits(days, K), mk.cross_validate(MODELS["logistic"], X, y, mk.time_splits(days, K))):
        first, last = int(days[te].min()) // 24, int(days[te].max()) // 24
        print(f"    {len(tr):>5} rows   days {first:>3} to {last:>3}   {f['bal']:.3f}")
    splits = mk.stratified_kfold(y, K, SEED)
    print("Part 2. Stratified folds: accuracy, balanced accuracy, recall and precision for escalations")
    rows = [("never escalates", lambda: mk.Majority(), 0.5), ("logistic, threshold 0.5", MODELS["logistic"], 0.5),
            ("logistic, threshold = base rate", MODELS["logistic"], "prior")]
    for name, make, t in rows:
        f = mk.cross_validate(make, X, y, splits, threshold=t)
        prec = [x["prec"] for x in f if x["prec"] == x["prec"]]           # NaN when nothing is flagged
        ptxt = f"{np.mean(prec):.3f}" if len(prec) == len(f) else "none flagged"
        print(f"  {name:<32} acc {mk.summary(f, 'acc')}  bal {mk.summary(f, 'bal')}  recall {mk.summary(f, 'rec')}  precision {ptxt}")
    one, cv = steadiness(X, y)
    print("Part 3. Logistic regression, 20 seeds (balanced accuracy)")
    print(f"  one 80/20 split      range {min(one):.3f} to {max(one):.3f}, SD {np.std(one, ddof=1):.3f}")
    print(f"  5-fold CV (mean)     range {min(cv):.3f} to {max(cv):.3f}, SD {np.std(cv, ddof=1):.3f}")
    print(f"  ratio of the two SDs {np.std(one, ddof=1) / np.std(cv, ddof=1):.1f}")


if __name__ == "__main__":
    main()
