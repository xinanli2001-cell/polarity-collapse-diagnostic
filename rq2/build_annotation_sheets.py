"""Build blind annotation sheets (WS2) for the sarcasm and mixed-sentiment sets.

Samples ~100 items per set, strips all proxy-gold/order info, and writes one xlsx
per annotator with dropdown-validated label columns. Sheets contain review text,
so they are written under annotation/ (gitignored) — not committed.

Run from repo root:  python3 rq2/build_annotation_sheets.py
"""
import csv, random
from pathlib import Path
from collections import defaultdict
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation

random.seed(42)
OUT = Path("annotation"); OUT.mkdir(exist_ok=True)
N = 100
ANNOTATORS = ["A", "B"]


def sample_sarcasm():
    rows = list(csv.DictReader(open("data/filatova_sarcasm.csv", encoding="utf-8")))
    # stratify by star bucket so the tricky 5-star ironic reviews are represented
    buckets = defaultdict(list)
    for r in rows:
        b = "neg" if int(r["stars"]) <= 2 else "pos" if int(r["stars"]) >= 4 else "neu"
        buckets[b].append(r)
    quota = {"neg": 55, "pos": 35, "neu": 10}
    picked = []
    for b, q in quota.items():
        random.shuffle(buckets[b])
        picked += buckets[b][:min(q, len(buckets[b]))]
    random.shuffle(picked)
    return [{"id": r["id"], "text": r["text"]} for r in picked[:N]]


def sample_mixed():
    rows = list(csv.DictReader(open("data/mixed_sentiment.csv", encoding="utf-8")))
    random.shuffle(rows)
    return [{"id": f"{r['pair_id']}_{r['order']}", "text": r["text"]} for r in rows[:N]]


def write_sheet(items, path, label_col, flag_col):
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "annotation"
    ws.append(["id", "text", label_col, flag_col, "notes"])
    for it in items:
        ws.append([it["id"], it["text"], "", "", ""])
    dv_lab = DataValidation(type="list", formula1='"positive,negative,neutral"', allow_blank=True)
    dv_flag = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv_lab); ws.add_data_validation(dv_flag)
    last = len(items) + 1
    dv_lab.add(f"C2:C{last}"); dv_flag.add(f"D2:D{last}")
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 90
    for c in ("C", "D", "E"):
        ws.column_dimensions[c].width = 18
    wb.save(path)


def main():
    sarc = sample_sarcasm()
    mixed = sample_mixed()
    for a in ANNOTATORS:
        write_sheet(sarc, OUT / f"sarcasm_annotator{a}.xlsx", "overall_sentiment", "is_sarcastic")
        write_sheet(mixed, OUT / f"mixed_annotator{a}.xlsx", "overall_sentiment", "is_mixed")
    # keep a private key mapping id->proxy gold for later comparison (gitignored)
    with (OUT / "_proxy_gold_key.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["set", "id", "proxy_gold"])
        for r in csv.DictReader(open("data/filatova_sarcasm.csv", encoding="utf-8")):
            w.writerow(["sarcasm", r["id"], r["gold_sentiment"]])
        for r in csv.DictReader(open("data/mixed_sentiment.csv", encoding="utf-8")):
            w.writerow(["mixed", f"{r['pair_id']}_{r['order']}", r["gold_sentiment"]])
    print(f"Wrote sheets to {OUT}/ : sarcasm & mixed x annotators {ANNOTATORS} ({N} items each)")
    print("  hand sarcasm_annotatorA.xlsx to annotator A, ...B.xlsx to annotator B (same for mixed).")
    print("  annotators fill overall_sentiment + the flag column; return the files.")


if __name__ == "__main__":
    main()
