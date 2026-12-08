"""Significance analysis for the intervention results.

Two complementary tests, both respecting that the 3+ variants of a fact are PAIRED
(the resampling/pairing unit is the fact, not the row):

1. Cluster bootstrap over facts -> 95% CI for each metric per model, and for
   pairwise model differences (CI excluding 0 => significant difference).
2. McNemar exact test on flip outcomes for key model pairs, over the shared 168
   cued variants (paired binary: did model A / model B flip vs its own none-variant).

Reads outputs/intervention/preds_<model>.json (written by run.py).
Run from repo root:  python3 intervention/stats.py
"""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intervention import metrics as MET

OUT = Path("outputs/intervention")
B = 2000
random.seed(42)

METRICS = ["flip_rate", "cue_consistency_error", "context_retention", "none_context_acc"]


def load_preds():
    d = {}
    for p in sorted(OUT.glob("preds_*.json")):
        name = p.stem.replace("preds_", "")
        recs = json.load(open(p))
        for r in recs:
            r["fact_id"] = int(r["fact_id"])
        d[name] = recs
    return d


def by_fact(recs):
    m = {}
    for r in recs:
        m.setdefault(r["fact_id"], []).append(r)
    return m


def ci(vals, lo=2.5, hi=97.5):
    s = sorted(vals)
    n = len(s)
    return s[int(lo/100*n)], s[int(hi/100*n)]


def bootstrap(preds):
    fact_ids = sorted({r["fact_id"] for r in next(iter(preds.values()))})
    per_model = {m: by_fact(recs) for m, recs in preds.items()}
    # point estimates
    point = {m: MET.compute(sum(fb.values(), [])) for m, fb in per_model.items()}
    # bootstrap distributions
    dist = {m: {k: [] for k in METRICS} for m in preds}
    diff = {}  # (a,b,metric) -> list
    models = list(preds)
    for _ in range(B):
        sample = [random.choice(fact_ids) for _ in fact_ids]
        computed = {}
        for m in models:
            recs = []
            for fid in sample:
                recs += per_model[m][fid]
            computed[m] = MET.compute(recs)
            for k in METRICS:
                dist[m][k].append(computed[m][k])
        for i in range(len(models)):
            for j in range(len(models)):
                if i == j:
                    continue
                for k in METRICS:
                    diff.setdefault((models[i], models[j], k), []).append(
                        computed[models[i]][k] - computed[models[j]][k])
    return point, dist, diff, models


def mcnemar(preds, a, b):
    """Paired test on flip outcomes over the shared cued variants."""
    fa = {r["fact_id"]: r for r in preds[a] if r["variant"] == "none"}
    fb = {r["fact_id"]: r for r in preds[b] if r["variant"] == "none"}
    a_only = b_only = 0
    for ra, rb in zip([r for r in preds[a] if r["variant"] != "none"],
                      [r for r in preds[b] if r["variant"] != "none"]):
        a_flip = ra["pred"] != fa[ra["fact_id"]]["pred"]
        b_flip = rb["pred"] != fb[rb["fact_id"]]["pred"]
        if a_flip and not b_flip:
            a_only += 1
        elif b_flip and not a_flip:
            b_only += 1
    n = a_only + b_only
    # exact McNemar = two-sided binomial test vs p=0.5 on discordant pairs
    try:
        from scipy.stats import binomtest
        p = binomtest(min(a_only, b_only), n, 0.5).pvalue if n else 1.0
    except Exception:
        p = float("nan")
    return a_only, b_only, p


def main():
    preds = load_preds()
    point, dist, diff, models = bootstrap(preds)

    print(f"=== 95pct bootstrap CIs per model (cluster bootstrap over facts, B={B}) ===")
    for k in METRICS:
        print(f"\n{k}:")
        for m in models:
            lo, hi = ci(dist[m][k])
            print(f"  {m:10} {point[m][k]:.3f}  [{lo:.3f}, {hi:.3f}]")

    print("\n=== Pairwise differences (95% CI; * = excludes 0 = significant) ===")
    order = ["baseline", "bert", "extended", "roberta"]
    order = [m for m in order if m in models]
    for k in ["flip_rate", "cue_consistency_error", "context_retention"]:
        print(f"\n{k}:")
        for i in range(len(order)):
            for j in range(i+1, len(order)):
                a, b = order[i], order[j]
                dvals = diff[(a, b, k)]
                lo, hi = ci(dvals)
                sig = "*" if (lo > 0 or hi < 0) else " "
                mean = sum(dvals)/len(dvals)
                print(f"  {a:9} - {b:9}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] {sig}")

    print("\n=== McNemar exact on flip outcomes (key pairs) ===")
    pairs = [("baseline","bert"),("bert","extended"),("extended","roberta"),("bert","roberta")]
    for a, b in pairs:
        if a in models and b in models:
            ao, bo, p = mcnemar(preds, a, b)
            print(f"  {a:9} vs {b:9}: {a} flipped-only={ao}, {b} flipped-only={bo}, p={p:.2e}")

    # persist
    summary = {"point": point,
               "ci": {m: {k: list(ci(dist[m][k])) for k in METRICS} for m in models}}
    json.dump(summary, open(OUT/"stats_summary.json", "w"), indent=2)
    print(f"\nSaved to {OUT}/stats_summary.json")


if __name__ == "__main__":
    main()
