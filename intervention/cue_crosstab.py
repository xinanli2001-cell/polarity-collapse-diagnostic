"""Prediction cross-tab by (fact polarity x cue polarity).

The conflicting subset K mixes two very different cells:
    108 items = negative fact + positive cue
     48 items = positive fact + negative cue
A system with a directional bias scores very differently in the two cells while
its pooled CCE/CR look moderate. This script prints the full 3x3 cross-tab so
directional behaviour is visible instead of averaged away.

It exists because the pooled numbers concealed the single most important fact
about the GPT snapshots on this probe: they answer "negative" on essentially
every conflicting item, which produces a high pooled context-retention score
without any context being retained.

Run from repo root:
    python3 intervention/cue_crosstab.py                       # all cached preds
    python3 intervention/cue_crosstab.py <preds.csv> [...]     # specific files
"""
import csv, sys, glob, json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["negative", "positive", "neutral"]


def crosstab(pred_of, rows, ctx):
    cells = defaultdict(Counter)
    for r in rows:
        cells[(ctx[r["fact_id"]], r["cue_polarity"])][pred_of(r)] += 1
    return cells


def constant_baseline_note():
    print("\nReference: a system answering 'negative' on every conflicting item scores")
    print("  pooled CCE = 48/156 = 0.308 and pooled CR = 108/156 = 0.692,")
    print("  purely because the conflicting set is 69% negative-fact items.")


def main():
    rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    ctx = {r["fact_id"]: r["context_polarity"] for r in rows if r["variant"] == "none"}
    paths = sys.argv[1:] or sorted(glob.glob("outputs/intervention/preds/*.csv"))
    dump = {}
    for p in paths:
        preds = {(r["fact_id"], r["variant"]): r["pred"]
                 for r in csv.DictReader(open(p, encoding="utf-8"))}
        name = Path(p).stem
        cells = crosstab(lambda r: preds.get((r["fact_id"], r["variant"])), rows, ctx)
        print(f"\n### {name}")
        dump[name] = {}
        for k in sorted(cells, key=lambda x: (x[0], str(x[1]))):
            c = cells[k]; tot = sum(c.values())
            top, n = c.most_common(1)[0]
            dump[name][f"{k[0]}|{k[1]}"] = {L: c.get(L, 0) for L in LABELS}
            print(f"  fact={k[0]:8} cue={str(k[1]):8} n={tot:3d}  "
                  + " ".join(f"{L[:3]}={c.get(L,0):3d}" for L in LABELS)
                  + f"   [{top} {n/tot:.0%}]")
    constant_baseline_note()
    out = Path("outputs/intervention/cue_crosstab.json")
    json.dump(dump, open(out, "w"), indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
