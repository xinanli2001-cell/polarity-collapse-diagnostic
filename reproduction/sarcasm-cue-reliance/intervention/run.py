"""Run the lexical-intervention experiment (RQ1) over available models.

1. Loads data/intervention.csv (run build_set.py first).
2. For each model, predicts label + proba on every variant.
3. Computes the four intervention metrics.
4. Prints a comparison table and saves per-row predictions + a metrics summary.

Run from repo root:  python3 intervention/run.py
"""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intervention import models as M
from intervention import metrics as MET

OUT = Path("outputs/intervention")


def load_set(path="data/intervention.csv"):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["fact_id"] = int(r["fact_id"])
    return rows


def run_model(model, rows):
    recs = []
    for r in rows:
        label, proba = model.predict(r["text"], aspect="overall")
        recs.append({**r, "pred": label, "proba": proba})
    return recs


def available_models():
    ms = [M.BaselineModel()]
    for loader, ckpt in [(M.load_bert, "checkpoints/bert_absa_best.pt"),
                         (M.load_extended, "checkpoints/extended_bert_best.pt"),
                         (M.load_roberta, "checkpoints/roberta_absa_best.pt")]:
        if Path(ckpt).exists():
            ms.append(loader())
        else:
            print(f"  (skip {ckpt} — not found)")
    return ms


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/intervention.csv"
    tag = "" if "natural" not in path else "_natural"
    rows = load_set(path)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"(dataset: {path})")
    summary = {}
    for model in available_models():
        recs = run_model(model, rows)
        # persist per-row predictions
        with (OUT / f"preds_{model.name}{tag}.json").open("w") as f:
            json.dump(recs, f, indent=2)
        summary[model.name] = MET.compute(recs)

    # save + print summary
    with (OUT / f"metrics_summary{tag}.json").open("w") as f:
        json.dump(summary, f, indent=2)

    cols = ["flip_rate", "flip_rate_pos_cue", "flip_rate_neg_cue",
            "delta_conf_pos", "delta_conf_neg",
            "cue_consistency_error", "context_retention", "none_context_acc"]
    print("\n=== Lexical Intervention — RQ1 results ===")
    print(f"(n_facts={list(summary.values())[0]['n_facts']}, "
          f"n_cued_variants={list(summary.values())[0]['n_cued']}, "
          f"n_conflict={list(summary.values())[0]['n_conflict']})\n")
    header = f"{'metric':24}" + "".join(f"{m:>12}" for m in summary)
    print(header)
    print("-" * len(header))
    for c in cols:
        line = f"{c:24}" + "".join(f"{summary[m][c]:>12.3f}" for m in summary)
        print(line)
    print("\nHigher flip_rate / cue_consistency_error = more lexical-cue reliance.")
    print("Higher context_retention / none_context_acc = more genuine context use.")
    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    main()
