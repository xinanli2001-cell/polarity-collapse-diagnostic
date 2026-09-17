"""Step 3: stronger statistics.
(a) Bootstrap CIs already in mixed_human_primary.json / add sarcasm here.
(b) TOST equivalence test for the mitigation 'no accuracy drop' claim (replaces p>0.05).
(c) Holm multiple-comparison correction across the mitigation metrics.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from scipy import stats

OUT = Path("outputs/intervention")


def tost_paired(baseline, augmented, margin):
    """TOST equivalence on paired differences d=baseline-augmented, H1: |mean d|<margin.
    Returns (mean_diff, p_tost, equivalent) at alpha=0.05 via the 90% CI rule."""
    d = np.array(baseline) - np.array(augmented)
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    # two one-sided tests
    t_low = (m - (-margin)) / se     # H0: d <= -margin
    t_high = (m - margin) / se       # H0: d >= margin
    p_low = 1 - stats.t.cdf(t_low, df)
    p_high = stats.t.cdf(t_high, df)
    p_tost = max(p_low, p_high)
    # 90% CI (alpha=0.05 TOST)
    tcrit = stats.t.ppf(0.95, df)
    lo, hi = m - tcrit*se, m + tcrit*se
    return m, p_tost, (lo > -margin and hi < margin), (lo, hi)


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = [0.0]*m
    prev = 0
    for rank, idx in enumerate(order):
        a = (m - rank) * pvals[idx]
        prev = max(prev, min(a, 1.0)); adj[idx] = prev
    return adj


def main():
    print("=== (b) TOST equivalence for mitigation in-domain macro-F1 (margin=0.05) ===")
    for arch, fn in [("BERT", "mitigation_metrics.json"), ("RoBERTa", "mitigation_metrics_roberta.json")]:
        d = json.load(open(OUT / fn))
        b = [m["test_macro_f1"] for m in d["per_seed"]["baseline"]]
        a = [m["test_macro_f1"] for m in d["per_seed"]["augmented"]]
        mean, p, eq, ci = tost_paired(b, a, 0.05)
        print(f"  {arch:8} mean diff(base-aug)={mean:+.3f}  90% CI [{ci[0]:+.3f},{ci[1]:+.3f}]  "
              f"TOST p={p:.3f}  equivalent@±0.05: {eq}")

    print("\n=== (c) Holm-corrected mitigation improvement p-values (Wilcoxon, per arch) ===")
    from scipy.stats import wilcoxon
    for arch, fn in [("BERT", "mitigation_metrics.json"), ("RoBERTa", "mitigation_metrics_roberta.json")]:
        d = json.load(open(OUT / fn))
        keys = ["flip_rate", "cue_consistency_error", "context_retention"]
        raw = []
        for k in keys:
            b = [m[k] for m in d["per_seed"]["baseline"]]; a = [m[k] for m in d["per_seed"]["augmented"]]
            raw.append(wilcoxon(b, a).pvalue)
        adj = holm(raw)
        print(f"  {arch}:")
        for k, r, h in zip(keys, raw, adj):
            print(f"    {k:24} raw p={r:.3f}  Holm p={h:.3f}")


if __name__ == "__main__":
    main()
