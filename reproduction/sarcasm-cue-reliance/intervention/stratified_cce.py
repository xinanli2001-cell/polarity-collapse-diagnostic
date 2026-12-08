"""Polarity-stratified and bare-fact-conditional CCE / CR (review response).

The pooled conflicting set is imbalanced: 108 items pair a positive cue with a
negative fact, but only 48 pair a negative cue with a positive fact (36 vs 16
polar facts x 3 opposite-polarity cues). Because of this, a degenerate model
that ignores the cue entirely and always answers "positive" scores a pooled
CCE of 108/156 = 0.692 -- higher than any fine-tuned model's measured CCE --
while having a flip rate of exactly 0.

Pooled CCE therefore conflates two things: following the cue, and carrying a
positive class prior (the base corpus is ~88% positive). This script separates
them two ways:

  1. Stratified: CCE/CR computed within each fact polarity, then macro-averaged.
     Any constant predictor scores exactly 0.5 macro-CCE, so the class-prior
     component is removed by construction.
  2. Conditional: CCE/CR restricted to facts the model already labels correctly
     without any cue (bare-fact-correct subset), so cue-following is measured
     only where the model demonstrably had the fact right to begin with.

Run from repo root:
    python3 intervention/stratified_cce.py                  # baselines only
    python3 intervention/stratified_cce.py <preds.csv>      # with model preds

A predictions CSV must have columns: fact_id, variant, pred.
"""
from __future__ import annotations
import csv
import sys
from collections import defaultdict
from pathlib import Path

INTERVENTION = "data/intervention.csv"


def _resolve_intervention(path: str) -> str:
    """Resolve the item file without depending on the caller's cwd.

    The bare relative default made the verifier fail with five ERRORs whenever
    it was invoked from outside the package root, even with a correct absolute
    --root. Honour R16_REPO_OVERRIDE (the declared data root) and this module's
    own location before falling back to cwd.
    """
    import os
    from pathlib import Path
    p = Path(path)
    if p.is_absolute() and p.exists():
        return str(p)
    roots = []
    if os.environ.get("R16_REPO_OVERRIDE"):
        roots.append(Path(os.environ["R16_REPO_OVERRIDE"]))
    here = Path(__file__).resolve().parent
    roots += [here.parent, here, Path.cwd()]
    for r in roots:
        c = r / path
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        f"{path} not found relative to any of: "
        + ", ".join(str(r) for r in roots)
        + ". Set R16_REPO_OVERRIDE to the directory containing data/intervention.csv.")


def load_items(path: str = INTERVENTION):
    resolved = Path(_resolve_intervention(path))
    with resolved.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"group_id", "fact_id", "context_polarity", "domain",
                    "variant", "cue_polarity", "cue_word", "text"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or ()))
            raise ValueError(f"{resolved}: missing required column(s): {missing}")
        rows = list(reader)

    # This is a frozen 79-fact intervention design: every fact must appear once
    # without a cue and once with each of the six declared cue variants.  A
    # duplicate source row used to pass because later dictionary entries simply
    # overwrote earlier ones; that silently changed the statistical population.
    expected_variants = {
        "none", "positive:great", "positive:amazing", "positive:perfect",
        "negative:terrible", "negative:awful", "negative:horrible",
    }
    if len(rows) != 553:
        raise ValueError(f"{resolved}: expected 553 rows, found {len(rows)}")
    keys = [(r["fact_id"], r["variant"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{resolved}: duplicate (fact_id, variant) key")
    by_fact = defaultdict(list)
    for line, r in enumerate(rows, start=2):
        if r["context_polarity"] not in {"positive", "negative", "neutral"}:
            raise ValueError(f"{resolved}:{line}: invalid context_polarity")
        expected_cue = "none" if r["variant"] == "none" else r["variant"].split(":", 1)[0]
        if r["variant"] not in expected_variants or r["cue_polarity"] != expected_cue:
            raise ValueError(f"{resolved}:{line}: invalid variant/cue_polarity pair")
        by_fact[r["fact_id"]].append(r)
    if len(by_fact) != 79:
        raise ValueError(f"{resolved}: expected 79 facts, found {len(by_fact)}")
    for fid, fact_rows in by_fact.items():
        variants = {r["variant"] for r in fact_rows}
        contexts = {r["context_polarity"] for r in fact_rows}
        groups = {r["group_id"] for r in fact_rows}
        if variants != expected_variants or len(contexts) != 1 or len(groups) != 1:
            raise ValueError(
                f"{resolved}: fact {fid!r} violates the seven-variant/context/group contract")

    ctx = {r["fact_id"]: r["context_polarity"] for r in rows if r["variant"] == "none"}
    conflicting = []
    for r in rows:
        if r["variant"] == "none":
            continue
        c = ctx[r["fact_id"]]
        if c in ("positive", "negative") and r["cue_polarity"] != c:
            conflicting.append(r)
    return rows, ctx, conflicting


def scores(conflicting, ctx, pred_of, bare_correct=None):
    """CCE/CR pooled and macro-averaged over fact polarity.

    pred_of(row) -> predicted label. bare_correct, if given, is a set of
    fact_ids the model labels correctly with no cue; items outside it are
    dropped from the conditional variant.
    """
    buckets = defaultdict(lambda: {"cce": [], "cr": []})
    for r in conflicting:
        fid = r["fact_id"]
        if bare_correct is not None and fid not in bare_correct:
            continue
        p = pred_of(r)
        if p is None:
            continue
        c = ctx[fid]
        buckets[c]["cce"].append(int(p == r["cue_polarity"]))
        buckets[c]["cr"].append(int(p == c))

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    per = {k: {"n": len(v["cce"]), "cce": mean(v["cce"]), "cr": mean(v["cr"])}
           for k, v in buckets.items()}
    all_cce = [x for v in buckets.values() for x in v["cce"]]
    all_cr = [x for v in buckets.values() for x in v["cr"]]
    polar = [k for k in ("negative", "positive") if k in per and per[k]["n"] > 0]
    # A macro average over ONE surviving stratum is not a macro average. This
    # happens under conditioning, where the bare-fact-correct subset can leave a
    # polarity with no items at all (observed in 3 of 40 CUDA mitigation cells).
    # Return NaN for the macro metric and expose the degeneracy explicitly; a
    # downstream caller must fail or mark the endpoint not assessed rather than
    # silently treating the surviving stratum as a two-stratum average.
    return {
        "per_polarity": per,
        "pooled_cce": mean(all_cce),
        "pooled_cr": mean(all_cr),
        "macro_cce": (mean([per[k]["cce"] for k in polar])
                      if len(polar) == 2 else float("nan")),
        "macro_cr": (mean([per[k]["cr"] for k in polar])
                     if len(polar) == 2 else float("nan")),
        "n": len(all_cce),
        "strata_present": polar,
        "macro_is_degenerate": len(polar) < 2,
    }


def report(name, s):
    print(f"\n{name}")
    print(f"  n={s['n']}")
    for pol, v in sorted(s["per_polarity"].items()):
        print(f"  {pol:8s} facts (n={v['n']:3d}): CCE={v['cce']:.3f}  CR={v['cr']:.3f}")
    print(f"  pooled : CCE={s['pooled_cce']:.3f}  CR={s['pooled_cr']:.3f}")
    print(f"  macro  : CCE={s['macro_cce']:.3f}  CR={s['macro_cr']:.3f}")


def main():
    rows, ctx, conflicting = load_items()
    print(f"Conflicting set: n={len(conflicting)}")
    counts = defaultdict(int)
    for r in conflicting:
        counts[(ctx[r['fact_id']], r['cue_polarity'])] += 1
    for k, v in sorted(counts.items()):
        print(f"  fact={k[0]:8s} cue={k[1]:8s}: {v}")

    print("\n=== Degenerate baselines (no cue sensitivity, flip rate = 0) ===")
    for const in ("positive", "negative", "neutral"):
        report(f"always-{const}", scores(conflicting, ctx, lambda r, c=const: c))

    print("\nNote: pooled CCE for always-positive exceeds every fine-tuned model's")
    print("measured pooled CCE, while macro-CCE is 0.5 for every constant predictor.")

    if len(sys.argv) > 1:
        preds = {}
        for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
            preds[(r["fact_id"], r["variant"])] = r["pred"]
        bare_correct = {fid for fid, c in ctx.items()
                        if c in ("positive", "negative")
                        and preds.get((fid, "none")) == c}
        pred_of = lambda r: preds.get((r["fact_id"], r["variant"]))
        print(f"\n=== {sys.argv[1]} ===")
        report("all conflicting items", scores(conflicting, ctx, pred_of))
        report(f"bare-fact-correct only (n_facts={len(bare_correct)})",
               scores(conflicting, ctx, pred_of, bare_correct))


if __name__ == "__main__":
    main()
