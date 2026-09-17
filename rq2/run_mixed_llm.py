"""LLM on the mixed-sentiment set (RQ2). Same metrics as rq2/run_mixed.py.
Requires OPENAI_API_KEY. Usage: python3 rq2/run_mixed_llm.py [model_id]"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score
from intervention.llm import LLMModel

OUT = Path("outputs/rq2"); OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open("data/mixed_sentiment.csv", encoding="utf-8")))
for r in rows:
    r["pair_id"] = int(r["pair_id"])

model_id = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-2024-11-20"
llm = LLMModel(model_id)
gold = [r["gold_sentiment"] for r in rows]
preds = [llm.predict(r["text"], "overall")[0] for r in rows]

follows_second = sum(p == r["second_polarity"] for p, r in zip(preds, rows)) / len(rows)
follows_first = sum(p == r["first_polarity"] for p, r in zip(preds, rows)) / len(rows)
neutral = sum(p == "neutral" for p in preds) / len(rows)
bypair = {}
for p, r in zip(preds, rows):
    bypair.setdefault(r["pair_id"], {})[r["order"]] = p
flips = [d["pos_but_neg"] != d["neg_but_pos"] for d in bypair.values() if len(d) == 2]
s = {"but_rule_acc": accuracy_score(gold, preds), "follows_second_rate": follows_second,
     "follows_first_rate": follows_first, "order_flip_rate": sum(flips)/len(flips),
     "neutral_rate": neutral, "n": len(rows)}
json.dump(s, open(OUT / f"mixed_metrics_{model_id}.json", "w"), indent=2)
print(f"=== Mixed-sentiment — {model_id} (n={len(rows)}) ===")
for k, v in s.items():
    print(f"  {k:22} {v:.3f}" if isinstance(v, float) else f"  {k:22} {v}")
