"""WS3 significance for the scaled intervention results.

Two variance sources handled separately:
  - fine-tuned models have TRAINING (seed) variance -> paired tests across the 5
    per-seed metric values (Wilcoxon signed-rank; one-sample vs a deterministic
    model's point value).
  - VADER and the LLMs are deterministic -> cluster bootstrap over the 79 facts
    gives their 95% CIs.

Headline claims tested (flip_rate, context_retention):
  H1  fine-tuned << VADER          (one-sample: 5 per-seed values vs VADER point)
  H2  LLM << fine-tuned            (one-sample: 5 per-seed values vs LLM point)
  H3  RoBERTa vs BERT/Extended     (paired Wilcoxon across seeds)

Run from repo root:  python3 intervention/significance.py
"""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy.stats import wilcoxon
from intervention import metrics as MET

OUT = Path("outputs/intervention")
random.seed(42)
FINE = ["bert", "extended", "roberta"]
HEAD = ["flip_rate", "context_retention"]


def load_multiseed():
    d = json.load(open(OUT / "multiseed_metrics.json"))
    return d["per_seed"]["expanded"]  # arch -> [per-seed metric dicts]


def det_point(name_glob):
    """Point metric for a deterministic model from its saved per-row preds."""
    files = list(OUT.glob(name_glob))
    if not files:
        return None
    recs = json.load(open(files[0]))
    for r in recs:
        r["fact_id"] = int(r["fact_id"])
    return recs


def bootstrap_ci(recs, key, B=2000):
    by = {}
    for r in recs:
        by.setdefault(r["fact_id"], []).append(r)
    fids = list(by)
    vals = []
    for _ in range(B):
        samp = [random.choice(fids) for _ in fids]
        rr = []
        for f in samp:
            rr += by[f]
        vals.append(MET.compute(rr)[key])
    vals.sort()
    return MET.compute(sum(by.values(), []))[key], vals[int(.025*B)], vals[int(.975*B)]


def one_sample(vals, point, alt):
    """Wilcoxon signed-rank of per-seed vals against a constant point value."""
    diffs = [v - point for v in vals]
    try:
        p = wilcoxon(diffs, alternative=alt, zero_method="wilcox").pvalue
    except ValueError:
        p = float("nan")
    n_beyond = sum((d < 0) if alt == "less" else (d > 0) for d in diffs)
    return p, f"{n_beyond}/{len(vals)}"


def main():
    per_seed = load_multiseed()
    vader = det_point("preds_baseline.json")
    llm = det_point("preds_llm:gpt-4o.json") or det_point("preds_llm*.json")

    print("=== Deterministic model 95% bootstrap CIs (over 79 facts) ===")
    det = {}
    for label, recs in [("VADER", vader), ("gpt-4o", llm)]:
        if recs is None:
            continue
        det[label] = {}
        for k in HEAD:
            pt, lo, hi = bootstrap_ci(recs, k)
            det[label][k] = pt
            print(f"  {label:8} {k:20} {pt:.3f}  [{lo:.3f}, {hi:.3f}]")

    print("\n=== H1: fine-tuned flip << VADER; H2: fine-tuned flip >> LLM (one-sample Wilcoxon over 5 seeds) ===")
    for k in HEAD:
        print(f"\n[{k}]")
        for arch in FINE:
            vals = [m[k] for m in per_seed[arch]]
            line = f"  {arch:9} seeds={[round(v,2) for v in vals]}"
            if "VADER" in det:
                alt = "less" if k == "flip_rate" else "greater"
                # H1 direction: for flip, fine-tuned < VADER; for retention, fine-tuned < VADER too (VADER low) -> skip retention H1
                if k == "flip_rate":
                    p, n = one_sample(vals, det["VADER"][k], "less")
                    line += f" | vs VADER({det['VADER'][k]:.2f}): {n} below, p={p:.3f}"
            if "gpt-4o" in det:
                if k == "flip_rate":
                    p, n = one_sample(vals, det["gpt-4o"][k], "greater")
                    line += f" | vs LLM({det['gpt-4o'][k]:.2f}): {n} above, p={p:.3f}"
                else:  # retention: fine-tuned < LLM
                    p, n = one_sample(vals, det["gpt-4o"][k], "less")
                    line += f" | vs LLM({det['gpt-4o'][k]:.2f}): {n} below, p={p:.3f}"
            print(line)

    print("\n=== H3: pairwise among fine-tuned (paired Wilcoxon across 5 seeds) ===")
    for k in HEAD:
        print(f"\n[{k}]")
        for i in range(len(FINE)):
            for j in range(i+1, len(FINE)):
                a, b = FINE[i], FINE[j]
                va = [m[k] for m in per_seed[a]]
                vb = [m[k] for m in per_seed[b]]
                try:
                    p = wilcoxon(va, vb).pvalue
                except ValueError:
                    p = float("nan")
                print(f"  {a:9} vs {b:9}: mean {sum(va)/5:.3f} vs {sum(vb)/5:.3f}  p={p:.3f}")

    json.dump({"deterministic": det}, open(OUT / "significance_summary.json", "w"), indent=2)
    print(f"\nNote: n=5 seeds -> Wilcoxon minimum two-sided p=0.0625, one-sided p=0.031.")
    print("Saved outputs/intervention/significance_summary.json")


if __name__ == "__main__":
    main()
