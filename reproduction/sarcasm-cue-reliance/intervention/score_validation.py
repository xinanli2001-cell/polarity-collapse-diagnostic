"""Step 3a scoring: human-validation analysis for the expanded (260-item)
utterance-validation round, per the plan's three-tier design:

  1. Annotation RELIABILITY   -- Cohen's kappa, raw agreement, confusion
     matrix per dimension; Gwet's AC1 as a sensitivity check when a
     dimension's category distribution is highly skewed (kappa is known
     to behave oddly -- the "kappa paradox" -- under high skew).
  2. CONSTRUCT VALIDITY        -- on conflicting items where the two
     annotators agree, does the agreed judgment (speaker_stance) match
     the fact's context_polarity? Reported with a percentile bootstrap CI.
  3. ECOLOGICAL VALIDITY       -- fraction judged natural, broken down by
     context_polarity, cue_word, and domain (not just a single pooled
     number).

Reports FOUR views of the construct-validity numbers, per the plan:
  (a) all 156 conflicting items
  (b) items where both annotators agree
  (c) items where both agree AND both judge the item natural
  (d) after third-party arbitration of disagreements (if an arbitrator
      file is provided), as a sensitivity check

Reads (paths overridable via --dir):
  annotation/validation_annotatorA_batch1.xlsx
  annotation/validation_annotatorA_batch2.xlsx
  annotation/validation_annotatorB_batch1.xlsx
  annotation/validation_annotatorB_batch2.xlsx
  annotation/_validation_key_PRIVATE.csv
  annotation/validation_arbitrator.xlsx   (optional; same schema, only the
      disputed ids, filled in by the third-party arbitrator)

Run from repo root: python3 intervention/score_validation.py
"""
from __future__ import annotations
import argparse
import csv
import json
import random
from pathlib import Path

import openpyxl
from sklearn.metrics import cohen_kappa_score, confusion_matrix

DIMS = ["overall_sentiment", "speaker_stance", "is_sarcastic", "is_natural"]
SENT = ["positive", "negative", "neutral"]
YN = ["yes", "no"]
B_BOOTSTRAP = 2000


def read_sheet(path: Path) -> dict[str, dict]:
    ws = openpyxl.load_workbook(path).active
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(c).strip() for c in rows[0]]
    out = {}
    for r in rows[1:]:
        if r[0] is None:
            continue
        rec = dict(zip(hdr, r))
        out[str(r[0]).strip()] = {
            d: (str(rec[d]).strip().lower() if rec.get(d) else "") for d in DIMS
        }
    return out


def read_annotator(ann_dir: Path, letter: str) -> dict[str, dict]:
    merged = {}
    for b in (1, 2):
        p = ann_dir / f"validation_annotator{letter}_batch{b}.xlsx"
        if p.exists():
            merged.update(read_sheet(p))
    return merged


def gwet_ac1(a: list[str], b: list[str], categories: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    # pi_j: average, across the two raters, of the proportion assigned to
    # category j.
    q = len(categories)
    pe = 0.0
    for cat in categories:
        pj_a = a.count(cat) / n
        pj_b = b.count(cat) / n
        pi_j = (pj_a + pj_b) / 2
        pe += pi_j * (1 - pi_j)
    pe = pe / (q - 1) if q > 1 else 0.0
    if pe == 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def bootstrap_ci_ratio(hits: list[int], B: int = B_BOOTSTRAP, seed: int = 13) -> tuple[float, float, float]:
    """hits: list of 0/1. Returns (point_estimate, ci_lo, ci_hi) via
    percentile bootstrap over items."""
    n = len(hits)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    point = sum(hits) / n
    boots = []
    for _ in range(B):
        sample = [hits[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * B)]
    hi = boots[int(0.975 * B) - 1]
    return (point, lo, hi)


def merge_arbitrated(a: dict, b: dict, arb: dict | None) -> dict[str, dict]:
    """Returns the 'working' label per item per dimension: where A and B
    agree, that label; where they disagree and an arbitrator ruling
    exists, the arbitrator's label; otherwise item stays unresolved for
    that dimension."""
    ids = set(a) | set(b)
    out = {}
    for i in ids:
        rec = {}
        for d in DIMS:
            av, bv = a.get(i, {}).get(d, ""), b.get(i, {}).get(d, "")
            if av and av == bv:
                rec[d] = av
            elif arb and i in arb and arb[i].get(d):
                rec[d] = arb[i][d]
            else:
                rec[d] = None
        out[i] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="annotation")
    args = ap.parse_args()
    ann_dir = Path(args.dir)

    A = read_annotator(ann_dir, "A")
    B = read_annotator(ann_dir, "B")
    key = {r["id"]: r for r in csv.DictReader(open(ann_dir / "_validation_key_PRIVATE.csv"))}

    arb_path = ann_dir / "validation_arbitrator.xlsx"
    arb = read_sheet(arb_path) if arb_path.exists() else None

    ids = [i for i in A if i in B and i in key]
    print(f"doubly-labeled items with key: {len(ids)} (target 260)\n")

    res: dict = {"n_total": len(ids), "reliability": {}}

    print("=== 1. Reliability (Cohen's kappa, agreement, Gwet's AC1) ===")
    for d in DIMS:
        valid = SENT if d in ("overall_sentiment", "speaker_stance") else YN
        ii = [i for i in ids if A[i][d] in valid and B[i][d] in valid]
        a = [A[i][d] for i in ii]
        b = [B[i][d] for i in ii]
        if not ii:
            continue
        k = cohen_kappa_score(a, b, labels=valid)
        ag = sum(x == y for x, y in zip(a, b)) / len(ii)
        ac1 = gwet_ac1(a, b, valid)
        res["reliability"][d] = {"n": len(ii), "kappa": round(k, 3),
                                  "agreement": round(ag, 3), "gwet_ac1": round(ac1, 3)}
        print(f"  {d:18} n={len(ii):3}  kappa={k:.3f}  agreement={ag:.1%}  AC1={ac1:.3f}")
        skew = max(a.count(c) for c in valid) / len(ii) if ii else 0
        if skew > 0.85:
            print(f"    (distribution skewed {skew:.0%} toward one category — "
                  f"prefer AC1 over kappa here, kappa can be unstable under skew)")

    key_conf = {i for i, r in key.items()
                if r["cue_polarity"] in ("positive", "negative")
                and r["context_polarity"] in ("positive", "negative")
                and r["cue_polarity"] != r["context_polarity"]}
    key_none = {i for i, r in key.items() if r["cue_polarity"] == "none"}
    conf_ids = [i for i in ids if i in key_conf]
    none_ids = [i for i in ids if i in key_none]
    print(f"\nconflicting items in sample: {len(conf_ids)} (target 156); "
          f"no-cue items: {len(none_ids)} (target 52)")

    working = merge_arbitrated(A, B, arb)

    def view_report(name: str, item_ids: list[str]) -> dict:
        """Agreement-gated view: only counts items where `working[i]` has a
        resolved (agreed or arbitrated) speaker_stance. Used for views b/c/d,
        which are DEFINED as agreement-conditional by the plan."""
        hits = [int(working[i]["speaker_stance"] == key[i]["context_polarity"])
                for i in item_ids if working[i]["speaker_stance"] in SENT]
        n_scored = len(hits)
        point, lo, hi = bootstrap_ci_ratio(hits)
        out = {"n_items": len(item_ids), "n_resolved": n_scored,
               "matches_fact_rate": round(point, 3) if n_scored else None,
               "ci95": [round(lo, 3), round(hi, 3)] if n_scored else None}
        print(f"  [{name}] n_items={len(item_ids)} n_resolved={n_scored} "
              f"speaker_stance==fact rate={point:.3f} "
              f"95% CI=[{lo:.3f},{hi:.3f}]" if n_scored else
              f"  [{name}] n_items={len(item_ids)} n_resolved=0")
        return out

    def view_report_raw(name: str, item_ids: list[str]) -> dict:
        """UNGATED view: pools BOTH annotators' own individual judgments per
        item (2 observations/item, agreement not required) -- this is the
        genuine 'all conflicting items' baseline. Earlier versions of this
        script bugged view (a) to reuse the agreement-gated `working` dict,
        making it numerically identical to view (b); fixed here so the four
        views are actually distinct, per the plan."""
        hits = []
        for i in item_ids:
            for ann in (A, B):
                if ann[i]["speaker_stance"] in SENT:
                    hits.append(int(ann[i]["speaker_stance"] == key[i]["context_polarity"]))
        n_scored = len(hits)
        point, lo, hi = bootstrap_ci_ratio(hits)
        out = {"n_items": len(item_ids), "n_resolved": n_scored,
               "matches_fact_rate": round(point, 3) if n_scored else None,
               "ci95": [round(lo, 3), round(hi, 3)] if n_scored else None}
        print(f"  [{name}] n_items={len(item_ids)} n_judgments={n_scored} "
              f"(2 annotators x n_items, ungated) speaker_stance==fact rate={point:.3f} "
              f"95% CI=[{lo:.3f},{hi:.3f}]" if n_scored else
              f"  [{name}] n_items={len(item_ids)} n_judgments=0")
        return out

    print("\n=== 2. Construct validity (speaker_stance matches fact, on conflicting items) ===")
    print("Four views, per the plan:")
    agreed_conf = [i for i in conf_ids if A[i]["speaker_stance"] == B[i]["speaker_stance"]
                   and A[i]["speaker_stance"] in SENT]
    agreed_natural_conf = [i for i in agreed_conf
                            if A[i]["is_natural"] == "yes" and B[i]["is_natural"] == "yes"]
    resolved_conf = [i for i in conf_ids if working[i]["speaker_stance"] is not None]

    res["construct_validity"] = {
        "all_156_raw_ungated": view_report_raw("(a) all conflicting items, both annotators' raw judgments", conf_ids),
        "agreed": view_report("(b) both annotators agree", agreed_conf),
        "agreed_and_natural": view_report("(c) agree AND judged natural", agreed_natural_conf),
        "arbitrated_sensitivity": view_report("(d) after arbitration", resolved_conf),
    }
    if len(agreed_conf) == len(resolved_conf) and not arb:
        print("  NOTE: (b) and (d) are numerically identical in this run because no "
              "arbitrator file (validation_arbitrator.xlsx) has been scored yet -- "
              "(d) will diverge from (b) once disagreements are arbitrated.")

    print("\n=== 3. Ecological validity (fraction judged natural), by breakdown ===")
    def natural_rate(item_ids: list[str], group_key) -> dict:
        groups: dict[str, list[int]] = {}
        for i in item_ids:
            if A[i]["is_natural"] != B[i]["is_natural"] or A[i]["is_natural"] not in YN:
                continue
            g = group_key(key[i])
            groups.setdefault(g, []).append(int(A[i]["is_natural"] == "yes"))
        return {g: {"n": len(v), "natural_rate": round(sum(v) / len(v), 3)}
                for g, v in groups.items()}

    by_polarity = natural_rate(conf_ids, lambda r: r["context_polarity"])
    by_cue = natural_rate(conf_ids, lambda r: r["cue_word"])
    by_domain = natural_rate(conf_ids, lambda r: r["domain"])
    res["ecological_validity"] = {"by_context_polarity": by_polarity,
                                   "by_cue_word": by_cue, "by_domain": by_domain}
    print("  (each group below is the subset where BOTH annotators agreed on "
          "is_natural -- group sizes vary a lot because agreement rates differ "
          "by group; a low n means annotators disagreed often on that group, "
          "not that few such items exist -- treat any n<20 group as a small-"
          "sample caveat, not a settled rate)")
    for label, d in (("context_polarity", by_polarity), ("cue_word", by_cue), ("domain", by_domain)):
        print(f"  by {label}:")
        for g, v in sorted(d.items()):
            if v["n"] < 20:
                v["small_n_caveat"] = True
            flag = "  [SMALL N]" if v["n"] < 20 else ""
            print(f"    {g:16} n={v['n']:3}  natural_rate={v['natural_rate']:.1%}{flag}")

    Path("outputs/validation").mkdir(parents=True, exist_ok=True)
    out_path = Path("outputs/validation/expanded_validation_results.json")
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
