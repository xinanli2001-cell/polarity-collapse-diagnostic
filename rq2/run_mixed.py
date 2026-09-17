"""Evaluate models on the mixed-sentiment ('A, but B') set (RQ2, second half).

Metrics per model:
  - but_rule_acc        : accuracy vs the 'but'-rule gold (post-'but' clause wins)
  - follows_second_rate : fraction predicting the SECOND clause's polarity (= but-rule)
  - follows_first_rate  : fraction predicting the FIRST clause's polarity (recency-blind)
  - order_flip_rate     : per pair, does swapping order change the prediction?
                          (high = order-sensitive; the model reads position, not just lexicon)
  - neutral_rate        : fraction predicting neutral (hedging on the conflict)

Run from repo root (after checkpoints exist):  python3 rq2/run_mixed.py
"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score
from intervention import models as M

OUT = Path("outputs/rq2"); OUT.mkdir(parents=True, exist_ok=True)


def load():
    rows = list(csv.DictReader(open("data/mixed_sentiment.csv", encoding="utf-8")))
    for r in rows:
        r["pair_id"] = int(r["pair_id"])
    return rows


def models():
    ms = [M.BaselineModel()]
    for loader, ck in [(M.load_bert, "checkpoints/bert_absa_best.pt"),
                       (M.load_extended, "checkpoints/extended_bert_best.pt"),
                       (M.load_roberta, "checkpoints/roberta_absa_best.pt")]:
        if Path(ck).exists():
            ms.append(loader())
    return ms


def main():
    rows = load()
    gold = [r["gold_sentiment"] for r in rows]
    summary = {}
    for model in models():
        preds = [model.predict(r["text"], "overall")[0] for r in rows]
        acc = accuracy_score(gold, preds)
        follows_second = sum(p == r["second_polarity"] for p, r in zip(preds, rows)) / len(rows)
        follows_first = sum(p == r["first_polarity"] for p, r in zip(preds, rows)) / len(rows)
        neutral = sum(p == "neutral" for p in preds) / len(rows)
        # order flip: same pair, two orders -> different prediction?
        bypair = {}
        for p, r in zip(preds, rows):
            bypair.setdefault(r["pair_id"], {})[r["order"]] = p
        flips = [d["pos_but_neg"] != d["neg_but_pos"] for d in bypair.values() if len(d) == 2]
        order_flip = sum(flips) / len(flips) if flips else float("nan")
        summary[model.name] = {"but_rule_acc": acc, "follows_second_rate": follows_second,
                               "follows_first_rate": follows_first, "order_flip_rate": order_flip,
                               "neutral_rate": neutral, "n": len(rows)}
    json.dump(summary, open(OUT / "mixed_metrics.json", "w"), indent=2)

    print(f"=== RQ2 Mixed-sentiment ('A, but B', n={len(rows)}) ===")
    cols = ["but_rule_acc", "follows_second_rate", "follows_first_rate", "order_flip_rate", "neutral_rate"]
    print(f"{'model':12}" + "".join(f"{c:>20}" for c in cols))
    for m, s in summary.items():
        print(f"{m:12}" + "".join(f"{s[c]:>20.3f}" for c in cols))
    print("\nfollows_second = obeys the 'but' rule; order_flip = reads position, not just lexicon.")
    print(f"Saved {OUT}/mixed_metrics.json")


if __name__ == "__main__":
    main()
