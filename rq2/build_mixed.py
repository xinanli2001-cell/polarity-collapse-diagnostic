"""Build a mixed-sentiment ('A, but B') evaluation set (RQ2, second half).

Pairs a positive-context factual clause with a negative-context one via 'but',
in both orders. Gold follows the English 'but' rule: the post-'but' clause
carries the overall polarity (this is also how VADER treats 'but').

For each (pos, neg) pair we emit two items:
  pos_but_neg : "<pos>, but <neg>"  -> gold negative (neg is second)
  neg_but_pos : "<neg>, but <pos>"  -> gold positive (pos is second)

Columns: pair_id, order, first_polarity, second_polarity, gold_sentiment, text
Output: data/mixed_sentiment.csv
"""
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intervention.build_set import FACTS


def _clauses(polarity):
    return [c.rstrip(".") for c, p, _domain in FACTS if p == polarity]


def build_rows():
    pos = _clauses("positive")
    neg = _clauses("negative")
    rows = []
    pid = 0
    for pc in pos:
        for nc in neg:
            # order 1: pos, but neg  -> gold negative
            rows.append({"pair_id": pid, "order": "pos_but_neg",
                         "first_polarity": "positive", "second_polarity": "negative",
                         "gold_sentiment": "negative",
                         "text": f"{pc[0].upper()+pc[1:]}, but {nc}."})
            # order 2: neg, but pos  -> gold positive
            rows.append({"pair_id": pid, "order": "neg_but_pos",
                         "first_polarity": "negative", "second_polarity": "positive",
                         "gold_sentiment": "positive",
                         "text": f"{nc[0].upper()+nc[1:]}, but {pc}."})
            pid += 1
    return rows


def main():
    rows = build_rows()
    out = Path("data/mixed_sentiment.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {out}: {len(rows)} items ({len(rows)//2} pos/neg pairs x 2 orders)")
    print("  example:", rows[0]["text"], "->", rows[0]["gold_sentiment"])
    print("  example:", rows[1]["text"], "->", rows[1]["gold_sentiment"])


if __name__ == "__main__":
    main()
