"""Score WS2 annotation: Cohen's kappa between two annotators, agreement, an
adjudicated gold, and agreement of the human gold with the proxy gold.

Reads the two completed sheets per set from annotation/.
Run from repo root:  python3 rq2/score_annotation.py sarcasm
                     python3 rq2/score_annotation.py mixed
"""
import sys, csv
from pathlib import Path
import openpyxl
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ANN = Path("annotation")
LABELS = ["positive", "negative", "neutral"]


def read_sheet(path):
    ws = openpyxl.load_workbook(path).active
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h).strip() if h else "" for h in rows[0]]
    out = {}
    for r in rows[1:]:
        rec = dict(zip(hdr, r))
        if rec.get("id") is None:
            continue
        lab = str(rec.get("overall_sentiment") or "").strip().lower()
        out[str(rec["id"])] = lab
    return out


def load_proxy(set_name):
    key = ANN / "_proxy_gold_key.csv"
    if not key.exists():
        return {}
    return {r["id"]: r["proxy_gold"] for r in csv.DictReader(open(key))
            if r["set"] == set_name}


def main():
    set_name = sys.argv[1] if len(sys.argv) > 1 else "sarcasm"
    a = read_sheet(ANN / f"{set_name}_annotatorA.xlsx")
    b = read_sheet(ANN / f"{set_name}_annotatorB.xlsx")
    ids = [i for i in a if i in b and a[i] in LABELS and b[i] in LABELS]
    if not ids:
        print("No overlapping completed labels found. Are both sheets filled?")
        return
    la = [a[i] for i in ids]; lb = [b[i] for i in ids]
    kappa = cohen_kappa_score(la, lb, labels=LABELS)
    agree = sum(x == y for x, y in zip(la, lb)) / len(ids)
    print(f"=== {set_name}: {len(ids)} doubly-labeled items ===")
    print(f"Cohen's kappa = {kappa:.3f}   (>=0.6 substantial)")
    print(f"Percent agreement = {agree:.1%}")
    print("Confusion (rows=A, cols=B):", LABELS)
    for row in confusion_matrix(la, lb, labels=LABELS):
        print("  ", list(row))

    # adjudicated gold: agreements kept; disagreements flagged
    gold_rows, n_flag = [], 0
    for i in ids:
        if a[i] == b[i]:
            gold_rows.append({"id": i, "gold": a[i], "status": "agreed"})
        else:
            gold_rows.append({"id": i, "gold": "", "status": f"DISAGREE A={a[i]} B={b[i]}"})
            n_flag += 1
    out = ANN / f"{set_name}_gold.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "gold", "status"]); w.writeheader(); w.writerows(gold_rows)
    print(f"\n{n_flag} disagreements flagged for reconciliation -> {out}")

    # agreement with proxy gold (on agreed items)
    proxy = load_proxy(set_name)
    if proxy:
        agreed = [(i, a[i]) for i in ids if a[i] == b[i] and i in proxy]
        if agreed:
            match = sum(g == proxy[i] for i, g in agreed) / len(agreed)
            print(f"Human gold vs proxy gold ({set_name}): {match:.1%} match on {len(agreed)} agreed items.")


if __name__ == "__main__":
    main()
