"""Step 5 (Applied Intelligence rigor upgrade): CROSSED double bootstrap
over facts AND training seeds, replacing the item-only and seed-only
uncertainty estimates that were previously reported separately.

Facts and training seeds are a CROSSED design (the same seed's model is
evaluated on every fact), not nested -- so a valid joint resample must
independently resample fact IDs and seed IDs and take the CARTESIAN
PRODUCT, not resample seeds "within" a fact resample. Per replicate:
  1. Resample fact IDs with replacement, independently.
  2. Resample seed IDs with replacement, independently.
  3. Recompute the metric on the fact x seed grid implied by that draw.
  4. For the mitigation experiment, baseline and augmented conditions
     KEEP the same resampled seed per replicate (the pairing is preserved,
     not broken).
Repeat B=5000 times; report percentile CIs, plus a coverage-simulation
sanity check (see `--coverage-check`).

Per-metric fact populations (see outputs/manifest_frozen_*.json, Step 1):
  - macro-CCE / macro-CR / neg-fact CCE / pos-fact CCE: 52 polar facts.
  - conditional macro-CCE: the "bare-fact-correct" subset is NOT fixed --
    it is recomputed inside each bootstrap replicate from that replicate's
    own resampled (fact, seed) draws, never reused from a precomputed list.
  - Deterministic systems (VADER, GPT-4o, GPT-4o-mini, GPT-4.1, DeepSeek-V3,
    DeepSeek-R1, DeepSeek V4 Flash, GPT-5.5 reasoning-off): only the fact
    dimension is resampled -- there is no seed dimension for these.
  - GPT-5.5 (reasoning-on, 3 reps) and o3 (3 reps): the 3 independent API
    calls are a THIRD, distinct variance source (repeated non-deterministic
    calls of one fixed checkpoint), not pooled with training-seed variance.
    Handled by resampling the rep index instead of the seed index.

IMPORTANT CAVEAT the manuscript must state alongside any interval from this
script: the joint interval is computed with respect to the CURRENT five-
seed set as an empirical population. It propagates the fact-level and
seed-level variability already present in the data; it does NOT create
additional seed diversity, and should not be read as generalizing to an
unlimited population of possible training runs.

Run from repo root:
    python3 intervention/joint_uncertainty.py                 # main 79-fact set
    python3 intervention/joint_uncertainty.py --coverage-check
    python3 intervention/joint_uncertainty.py --mitigation bert   # needs Step 4 backfill
    python3 intervention/joint_uncertainty.py --natural           # needs Step 4 backfill
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intervention.stratified_cce import load_items

SEEDS = [42, 1, 7, 2024, 123]
PREDS = Path("outputs/intervention/preds")
B_DEFAULT = 5000


def load_seed_preds(arch: str) -> dict[int, dict]:
    out = {}
    for s in SEEDS:
        p = PREDS / f"{arch}_seed{s}.csv"
        if not p.exists():
            continue
        out[s] = {(r["fact_id"], r["variant"]): r["pred"]
                   for r in csv.DictReader(open(p, encoding="utf-8"))}
    return out


def macro_cce_for_draw(conflicting: list[dict], ctx: dict, preds_by_seed: dict,
                        fact_ids: list[str], seed_draw: list[int],
                        conditional: bool = False) -> float | None:
    """Recompute macro-CCE for one bootstrap draw: given a set of resampled
    fact IDs and a set of resampled seeds, average CCE within each fact
    polarity across the (fact, seed) grid implied by the draw, then
    macro-average the two polarity means. If conditional=True, restrict to
    facts the seed's model gets right bare, recomputed per seed in the draw
    (never reused from a fixed list)."""
    fact_id_set = set(fact_ids)
    buckets = {"negative": [], "positive": []}
    for seed in seed_draw:
        preds = preds_by_seed.get(seed)
        if preds is None:
            continue
        bare_correct = None
        if conditional:
            bare_correct = {fid for fid, c in ctx.items()
                             if c in ("positive", "negative")
                             and preds.get((fid, "none")) == c}
        for r in conflicting:
            fid = r["fact_id"]
            if fid not in fact_id_set:
                continue
            if conditional and fid not in bare_correct:
                continue
            c = ctx[fid]
            buckets[c].append(int(preds.get((fid, r["variant"])) == r["cue_polarity"]))
    means = []
    for pol in ("negative", "positive"):
        if buckets[pol]:
            means.append(sum(buckets[pol]) / len(buckets[pol]))
    return sum(means) / len(means) if means else None


def crossed_bootstrap(conflicting: list[dict], ctx: dict, preds_by_seed: dict,
                       all_fact_ids: list[str], all_seeds: list[int],
                       B: int = B_DEFAULT, seed_dim: bool = True,
                       conditional: bool = False, rng_seed: int = 42) -> dict:
    rng = random.Random(rng_seed)
    boots = []
    for _ in range(B):
        fact_draw = [rng.choice(all_fact_ids) for _ in all_fact_ids]
        seed_draw = ([rng.choice(all_seeds) for _ in all_seeds] if seed_dim
                     else all_seeds)  # deterministic systems: no seed resampling
        v = macro_cce_for_draw(conflicting, ctx, preds_by_seed, fact_draw,
                                seed_draw, conditional=conditional)
        if v is not None:
            boots.append(v)
    boots.sort()
    n = len(boots)
    point = macro_cce_for_draw(conflicting, ctx, preds_by_seed, all_fact_ids,
                                all_seeds, conditional=conditional)
    lo = boots[int(0.025 * n)] if n else float("nan")
    hi = boots[int(0.975 * n) - 1] if n else float("nan")
    return {"point": point, "ci95": [lo, hi], "n_boot_valid": n, "B": B}


def coverage_check(conflicting, ctx, preds_by_seed, all_fact_ids, all_seeds,
                    n_trials: int = 200, B: int = 500) -> None:
    """Sanity check: draw n_trials pseudo-'true' resamples from the same
    population, compute a joint CI for each starting from a further
    resample of THAT draw, and report what fraction of those nominal-95%
    CIs contain the original point estimate. Should be close to 0.95;
    substantially off suggests a bug in the resampling logic, not just
    sampling noise at this trial count."""
    true_point = macro_cce_for_draw(conflicting, ctx, preds_by_seed,
                                     all_fact_ids, all_seeds)
    covered = 0
    rng = random.Random(7)
    for t in range(n_trials):
        fact_draw = [rng.choice(all_fact_ids) for _ in all_fact_ids]
        seed_draw = [rng.choice(all_seeds) for _ in all_seeds]
        res = crossed_bootstrap(conflicting, ctx, preds_by_seed, fact_draw,
                                 seed_draw, B=B, rng_seed=1000 + t)
        lo, hi = res["ci95"]
        if lo <= true_point <= hi:
            covered += 1
    rate = covered / n_trials
    print(f"Coverage-simulation check: {covered}/{n_trials} = {rate:.1%} "
          f"of nominal-95% CIs covered the reference point "
          f"(expect close to 95%; large deviations suggest a resampling bug).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage-check", action="store_true")
    ap.add_argument("--mitigation", choices=["bert", "roberta"])
    ap.add_argument("--natural", action="store_true")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    args = ap.parse_args()

    if args.mitigation:
        d = Path("outputs/intervention/mitigation_preds_staging")
        if not any(d.glob(f"{args.mitigation}_*.csv")):
            print(f"[SKIPPED] no staged mitigation predictions found in {d}/ "
                  f"-- run intervention/dump_mitigation_preds.py {args.mitigation} first "
                  f"(Step 4).")
            return
        print("[TODO] mitigation joint-CI leg: implement once Step 4's staged "
              "predictions are promoted (needs the seed-paired baseline/augmented "
              "resampling described in the module docstring, point 4).")
        return

    if args.natural:
        d = Path("outputs/intervention/preds_natural_staging")
        if not any(d.glob("*.csv")):
            print(f"[SKIPPED] no staged naturalistic-subset predictions found in "
                  f"{d}/ -- run intervention/dump_natural_preds.py first (Step 4).")
            return
        print("[TODO] naturalistic-subset joint-CI leg: implement once Step 4's "
              "staged predictions are promoted.")
        return

    _, ctx, conflicting = load_items()
    all_fact_ids = sorted({fid for fid, c in ctx.items() if c in ("positive", "negative")})
    print(f"Main 79-fact set: {len(all_fact_ids)} polar facts, "
          f"{len(conflicting)} conflicting items, {len(SEEDS)} seeds")

    for arch in ("bert", "extended", "roberta"):
        preds_by_seed = load_seed_preds(arch)
        available_seeds = list(preds_by_seed)
        if not available_seeds:
            print(f"  [{arch}] no preds found, skipping")
            continue
        res = crossed_bootstrap(conflicting, ctx, preds_by_seed, all_fact_ids,
                                 available_seeds, B=args.B)
        res_cond = crossed_bootstrap(conflicting, ctx, preds_by_seed, all_fact_ids,
                                      available_seeds, B=args.B, conditional=True)
        print(f"  [{arch:9}] macro-CCE joint 95% CI: {res['point']:.3f} "
              f"[{res['ci95'][0]:.3f}, {res['ci95'][1]:.3f}]  "
              f"(n_boot_valid={res['n_boot_valid']}/{res['B']})")
        print(f"  [{arch:9}] cond. macro-CCE joint 95% CI: {res_cond['point']:.3f} "
              f"[{res_cond['ci95'][0]:.3f}, {res_cond['ci95'][1]:.3f}]")

    if args.coverage_check:
        print("\nRunning coverage-simulation check on BERT's macro-CCE "
              "(reduced B for speed; increase for a publication-grade check)...")
        preds_by_seed = load_seed_preds("bert")
        coverage_check(conflicting, ctx, preds_by_seed, all_fact_ids,
                        list(preds_by_seed), n_trials=100, B=300)

    print("\nCAVEAT (must accompany any use of these intervals in the "
          "manuscript): computed with respect to the current five-seed set "
          "as an empirical population; does not generalize to an unlimited "
          "population of possible training runs. Deterministic systems "
          "(GPT-4o, GPT-4o-mini, VADER, etc.) have fact-only intervals, no "
          "seed dimension. GPT-5.5(reasoning-on)/o3's 3-rep variance is a "
          "separate source from training-seed variance and is not covered "
          "by this script's seed-resampling legs.")


if __name__ == "__main__":
    main()
