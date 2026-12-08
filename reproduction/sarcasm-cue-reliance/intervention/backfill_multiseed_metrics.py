"""Backfill outputs/intervention/multiseed_metrics.json from the already-
frozen per-item predictions in outputs/intervention/preds/*.csv --
regenerates exactly what intervention/multiseed.py would have written for
the main 79-fact ("expanded") set, without retraining anything, since the
per-item predictions this needs already exist on disk (written by
intervention/stratified_multiseed.py for a different analysis, but the
underlying models/predictions are the same).

This exists because intervention/significance.py depends on this file and
it was never actually saved (confirmed missing during the Applied
Intelligence rigor-upgrade investigation) -- run_all_extended.sh's
--verify-only mode was failing on this exact gap.

Run from repo root: python3 intervention/backfill_multiseed_metrics.py
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intervention.metrics import compute

SEEDS = [42, 1, 7, 2024, 123]
ARCHES = ["bert", "extended", "roberta"]
PREDS = Path("outputs/intervention/preds")
INTERVENTION_CSV = "data/intervention.csv"
OUT = Path("outputs/intervention/multiseed_metrics.json")


def main() -> None:
    all_rows = list(csv.DictReader(open(INTERVENTION_CSV, encoding="utf-8")))
    domains = sorted({r.get("domain", "") for r in all_rows} - {""})

    results = {"expanded": {}}
    for arch in ARCHES:
        per_seed = []
        for seed in SEEDS:
            p = PREDS / f"{arch}_seed{seed}.csv"
            if not p.exists():
                print(f"  [WARN] missing {p}, skipping this seed")
                continue
            preds = {(r["fact_id"], r["variant"]): r["pred"]
                      for r in csv.DictReader(open(p, encoding="utf-8"))}
            recs = []
            for r in all_rows:
                rec = dict(r)
                rec["pred"] = preds.get((r["fact_id"], r["variant"]))
                rec["proba"] = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
                recs.append(rec)
            m = compute(recs)
            per_seed.append(m)
        results["expanded"][arch] = per_seed
        if per_seed:
            print(f"  {arch:9} exp.flip={per_seed[-1]['flip_rate']:.3f} "
                  f"(n_seeds={len(per_seed)})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"seeds": SEEDS, "datasets": ["expanded"], "domains": domains,
               "note": "backfilled from outputs/intervention/preds/*.csv "
                       "(stratified_multiseed.py's cached predictions) -- "
                       "not a fresh training run, see backfill_multiseed_metrics.py",
               "per_seed": results}, open(OUT, "w"), indent=2)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
