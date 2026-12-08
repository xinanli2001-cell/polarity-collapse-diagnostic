"""Conditional Macro-CCE for the ten-seed mitigation runs (R2.10).

Conditional metrics keep only conflict variants whose bare clause the same
run classifies correctly.  Per polarity p: CCE_p^cond = cue-matching share of
those variants.  Macro values are defined only when both polar strata are
nonempty; otherwise NA.  Paired contrasts use seeds defined at both ends.

Inputs
  CUDA: eligible_transitions.csv (rows "BERT (CUDA)" / "RoBERTa (CUDA)")
  MPS:  supp_outputs/e3_mitigation_preds/{arch}_{cond}_seed{s}.csv (primary probe)
Output
  mitigation_conditional_per_seed.csv, mitigation_conditional_summary.csv
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]
POL = ("negative", "positive")
OPP = {"negative": "positive", "positive": "negative"}


def fact_polarity():
    with (HERE / "supp_probes" / "intervention_unseen_initial.csv").open() as f:
        return {int(r["fact_id"]): r["context_polarity"] for r in csv.DictReader(f)}


def mps_strata(path, facts):
    """-> {pol: (eligible_facts, eligible_variants, cue, neutral, correct)}"""
    rows = list(csv.DictReader(path.open()))
    bare = {int(r["fact_id"]): r["pred"] for r in rows if r["variant"] == "none"}
    out = {}
    for p in POL:
        ok = {f for f, y in bare.items() if facts[f] == p and y == p}
        cue = neu = cor = n = 0
        for r in rows:
            f = int(r["fact_id"])
            if f not in ok or r["variant"] == "none":
                continue
            cpol = r["variant"].split(":")[0]
            if cpol != OPP[p]:
                continue  # agreeing cue, not a conflict
            n += 1
            cue += r["pred"] == cpol
            neu += r["pred"] == "neutral"
            cor += r["pred"] == p
        out[p] = (len(ok), n, cue, neu, cor)
    return out


def cuda_strata():
    out = {}
    with (HERE / "eligible_transitions.csv").open() as f:
        for r in csv.DictReader(f):
            if not r["system"].endswith("(CUDA)"):
                continue
            arch = r["system"].split()[0]
            cond, seed = r["run"].rsplit("_seed", 1)
            cond = {"baseline": "baseline", "augmented": "cca"}.get(cond, cond)
            out.setdefault((arch, cond, int(seed)), {})[r["fact_polarity"]] = tuple(
                int(r[k]) for k in ("eligible_facts", "eligible_variants", "cue", "neutral", "correct"))
    return out


def macro(strata, idx):
    if strata is None or any(strata[p][1] == 0 for p in POL):
        return None
    return sum(strata[p][idx] / strata[p][1] for p in POL) / 2


def fmt(x):
    return "NA" if x is None else f"{x:.6f}"


def main():
    facts = fact_polarity()
    cuda = cuda_strata()
    conds = {"CUDA": ("baseline", "cca"), "MPS_3cond": ("baseline", "ctrl_neutral", "cca")}
    data = {}
    for arch in ("BERT", "RoBERTa"):
        for s in SEEDS:
            for c in conds["MPS_3cond"]:
                fn = {"ctrl_neutral": "ctrl_neutral", "cca": "cca_sentiment"}.get(c, c)
                data[("MPS_3cond", arch, c, s)] = mps_strata(
                    HERE / "supp_outputs" / "e3_mitigation_preds" / f"{arch.lower()}_{fn}_seed{s}.csv", facts)
            for c in conds["CUDA"]:
                data[("CUDA", arch, c, s)] = cuda[(arch, c, s)]

    rows, summary = [], []
    for plat in ("CUDA", "MPS_3cond"):
        for arch in ("BERT", "RoBERTa"):
            for s in SEEDS:
                row = {"platform": plat, "architecture": arch, "seed": s}
                for c in ("baseline", "ctrl_neutral", "cca"):
                    tag = {"ctrl_neutral": "neutral"}.get(c, c)
                    st = data.get((plat, arch, c, s))
                    for p, short in zip(POL, ("neg", "pos")):
                        row[f"{tag}_{short}_facts"] = "NA" if st is None else st[p][0]
                    row[f"{tag}_cond_mcce"] = macro(st, 2)
                    row[f"{tag}_cond_mcr"] = macro(st, 4)
                    row[f"{tag}_cond_mneu"] = macro(st, 3)
                b, n, a = row["baseline_cond_mcce"], row["neutral_cond_mcce"], row["cca_cond_mcce"]
                row["cca_minus_baseline"] = None if None in (a, b) else a - b
                row["cca_minus_neutral"] = None if None in (a, n) else a - n
                rows.append(row)
            sub = [r for r in rows if r["platform"] == plat and r["architecture"] == arch]
            for ref in ("baseline", "neutral"):
                if plat == "CUDA" and ref == "neutral":
                    continue
                pair = [r for r in sub if r[f"cca_minus_{ref}"] is not None]
                k = len(pair)
                m = lambda key: sum(r[key] for r in pair) / k
                summary.append({
                    "platform": plat, "architecture": arch, "reference": ref,
                    "comparable_seeds": f"{k}/10",
                    "excluded_seeds": " ".join(str(r["seed"]) for r in sub if r[f"cca_minus_{ref}"] is None) or "-",
                    "ref_cond_mcce": m(f"{ref}_cond_mcce"), "cca_cond_mcce": m("cca_cond_mcce"),
                    "delta": m(f"cca_minus_{ref}"),
                    "seeds_reduced": sum(r[f"cca_minus_{ref}"] < 0 for r in pair),
                    "ref_cond_mcr": m(f"{ref}_cond_mcr"), "cca_cond_mcr": m("cca_cond_mcr"),
                })

    with (HERE / "mitigation_conditional_per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) if isinstance(v, float) or v is None else v for k, v in r.items()})
    with (HERE / "mitigation_conditional_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in r.items()})
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
