"""Write the VADER predictions required by E1, E2, E4, and E5.

This is a local, deterministic baseline.  It uses the project's BaselineModel
convention: VADER component scores as probabilities and compound thresholds
0.05/-0.05 for the discrete label.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import sys

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT / "verified_source"), str(OUT.parents[3] / "sarcasm-cue-reliance")]
from src.models.baseline import RuleBasedABSA
from intervention.models import BaselineModel

LABELS = ("positive", "negative", "neutral")
rule = RuleBasedABSA()
base = BaselineModel()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_predictions(rows: list[dict[str, str]], output: Path, *, text_key: str = "text") -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["row_id", "pred", "p_positive", "p_negative", "p_neutral"]
    # Preserve identifiers and labels useful for E4/E5 summaries.  E1/E2 keep
    # their exact fact_id/variant keys, with no text copied into the prediction.
    for key in (
        "fact_id",
        "variant",
        "item_id",
        "gold",
        "domain",
        "subset",
        "initial",
        "id",
        "pair_id",
        "order",
        "stars",
        "gold_sentiment",
    ):
        if rows and key in rows[0] and key not in fields:
            fields.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row_id, row in enumerate(rows):
            label = rule.predict(row[text_key], "overall")
            _, proba = base.predict(row[text_key], "overall")
            out = {"row_id": row_id, "pred": label}
            out.update({f"p_{name}": f"{proba[name]:.12g}" for name in LABELS})
            for key in fields:
                if key not in out and key != "row_id":
                    out[key] = row.get(key, "")
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("sarcasm-cue-reliance"))
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/APIN-D-26-13472_revision/analysis/supp_outputs")
    )
    args = parser.parse_args()
    data = args.repo / "data"

    # E1 main intervention.
    write_predictions(load_rows(data / "intervention.csv"), args.out / "preds_proba/vader.csv")

    # E2 frozen probe inputs, preserving the frozen input order in each file.
    probes = args.out.parent / "supp_probes"
    for probe_path in sorted(probes.glob("intervention_*.csv")):
        probe_name = probe_path.stem.removeprefix("intervention_")
        write_predictions(load_rows(probe_path), args.out / "e2_preds" / probe_name / "vader.csv")

    # E4 natural SemEval set.
    e4 = load_rows(args.out / "e4_natural_semeval_items.csv")
    write_predictions(e4, args.out / "e4_preds/vader.csv")

    # E5 RQ2 corpora.  These are already filtered/frozen local inputs.
    write_predictions(
        load_rows(data / "filatova_sarcasm.csv"), args.out / "e5_rq2_preds/sarcasm/vader.csv"
    )
    write_predictions(load_rows(data / "mixed_sentiment.csv"), args.out / "e5_rq2_preds/mixed/vader.csv")

    print("Wrote VADER predictions for E1, five E2 probes, E4, and E5.")


if __name__ == "__main__":
    main()
