"""RQ2: how do the models fare on sarcastic reviews?

Loads data/filatova_sarcasm.csv (author-star gold), runs each available model,
and reports:
  - accuracy / macro-F1 on the sarcastic set (absolute sarcasm performance)
  - surface_misled_rate: on negative-intent sarcasm (stars<=2), fraction predicted
    POSITIVE (i.e. fooled by positive surface wording) -- the sarcasm analog of
    RQ1's cue-consistency error.

Run from repo root AFTER checkpoints exist:  python3 rq2/run.py
"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score
from intervention import models as M

LABELS = ["positive", "negative", "neutral"]
OUT = Path("outputs/rq2"); OUT.mkdir(parents=True, exist_ok=True)


def load():
    rows = list(csv.DictReader(open("data/filatova_sarcasm.csv", encoding="utf-8")))
    for r in rows:
        r["stars"] = int(r["stars"])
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
    neg_intent = [i for i, r in enumerate(rows) if r["stars"] <= 2]
    summary = {}
    for model in models():
        preds = [model.predict(r["text"], "overall")[0] for r in rows]
        acc = accuracy_score(gold, preds)
        mf1 = f1_score(gold, preds, labels=LABELS, average="macro", zero_division=0)
        misled = sum(preds[i] == "positive" for i in neg_intent) / len(neg_intent)
        summary[model.name] = {"accuracy": acc, "macro_f1": mf1,
                               "surface_misled_rate": misled,
                               "n": len(rows), "n_neg_intent": len(neg_intent)}
    json.dump(summary, open(OUT / "sarcasm_metrics.json", "w"), indent=2)

    print(f"=== RQ2 Sarcasm (Filatova, n={len(rows)}, neg-intent n={len(neg_intent)}) ===")
    print(f"{'model':12}{'accuracy':>10}{'macro_f1':>10}{'surface_misled':>16}")
    for m, s in summary.items():
        print(f"{m:12}{s['accuracy']:>10.3f}{s['macro_f1']:>10.3f}{s['surface_misled_rate']:>16.3f}")
    print("\nsurface_misled_rate = on negative-intent (<=2 star) sarcasm, "
          "fraction predicted POSITIVE (fooled by surface wording).")
    print(f"Saved {OUT}/sarcasm_metrics.json")


if __name__ == "__main__":
    main()
