"""Run the zero-shot LLM baseline on BOTH the intervention set (RQ1/RQ3) and the
Filatova sarcasm set (RQ2), using the same metrics as the other models.

Requires OPENAI_API_KEY in the environment. Results are cached, so re-runs are free.

Usage:
  python3 intervention/run_llm.py                       # default gpt-4o-2024-11-20
  python3 intervention/run_llm.py gpt-4o-mini-2024-07-18
"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score
from intervention import metrics as MET
from intervention.llm import LLMModel

LABELS = ["positive", "negative", "neutral"]


def load_csv_rows(path, int_cols=()):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for c in int_cols:
            r[c] = int(r[c])
    return rows


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-2024-11-20"
    llm = LLMModel(model_id)
    print(f"LLM baseline: {model_id}  (cache: outputs/llm_cache/{model_id}.json)")

    # ---- RQ1/RQ3: intervention ----
    iv = load_csv_rows("data/intervention.csv", int_cols=("fact_id",))
    recs = [{**r, **dict(zip(("pred", "proba"), llm.predict(r["text"], "overall")))} for r in iv]
    iv_metrics = MET.compute(recs)
    Path("outputs/intervention").mkdir(parents=True, exist_ok=True)
    json.dump(recs, open(f"outputs/intervention/preds_{llm.name}.json", "w"), indent=2)
    print("\n=== Intervention (RQ1) — LLM ===")
    for k in ["flip_rate", "cue_consistency_error", "context_retention", "none_context_acc"]:
        print(f"  {k:24} {iv_metrics[k]:.3f}")

    # ---- RQ2: sarcasm ----
    sc = load_csv_rows("data/filatova_sarcasm.csv", int_cols=("stars",))
    gold = [r["gold_sentiment"] for r in sc]
    preds = [llm.predict(r["text"], "overall")[0] for r in sc]
    neg = [i for i, r in enumerate(sc) if r["stars"] <= 2]
    sarc = {"accuracy": accuracy_score(gold, preds),
            "macro_f1": f1_score(gold, preds, labels=LABELS, average="macro", zero_division=0),
            "surface_misled_rate": sum(preds[i] == "positive" for i in neg) / len(neg)}
    print("\n=== Sarcasm (RQ2) — LLM ===")
    for k, v in sarc.items():
        print(f"  {k:24} {v:.3f}")

    json.dump({"intervention": iv_metrics, "sarcasm": sarc},
              open(f"outputs/llm_cache/metrics_{model_id}.json", "w"), indent=2)
    print(f"\nSaved metrics for {model_id}.")


if __name__ == "__main__":
    main()
