"""Build the third-party arbitration sheet: every item where annotators A
and B disagreed on at least one of the four dimensions, for an independent
arbitrator (uninvolved in the original judgments, per the plan's Gate 0 /
Step 3a design) to resolve.

Same anonymized IDs as the original sheets (looked up from
annotation/_validation_key_PRIVATE.csv), same four-dimension schema so
intervention/score_validation.py's merge_arbitrated() can read it directly.
For context, each row also shows both annotators' answers per dimension
(reference-only columns, ignored by the scorer) and which dimensions
actually disagree, so the arbitrator's attention is focused; dimensions
where A and B already agree are pre-filled with that agreed value (the
scorer never overrides an agreed dimension with the arbitrator's entry
anyway, so this is just to avoid asking the arbitrator to re-judge settled
items).

Run from repo root: python3 intervention/build_arbitration_sheet.py
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import openpyxl
from openpyxl.styles import PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from intervention.score_validation import read_annotator, DIMS

ANN = Path("annotation")
OUT = ANN / "validation_arbitrator.xlsx"


def main() -> None:
    A = read_annotator(ANN, "A")
    B = read_annotator(ANN, "B")
    key = {r["id"]: r for r in csv.DictReader(open(ANN / "_validation_key_PRIVATE.csv"))}
    text_by_key = {(r["fact_id"], r["variant"]): r["text"]
                   for r in csv.DictReader(open("data/intervention.csv", encoding="utf-8"))}

    ids = [i for i in A if i in B and i in key]
    disputed = [i for i in ids if any(A[i][d] != B[i][d] for d in DIMS)]
    disputed.sort()

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "arbitration"
    cols = ["id", "text", "disagreed_dims"]
    for d in DIMS:
        cols += [f"A_{d}", f"B_{d}"]
    cols += DIMS + ["notes"]
    ws.append(cols)

    yellow = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")

    for i in disputed:
        r = key[i]
        text = text_by_key.get((r["fact_id"], r["variant"]), "")
        disagreed = [d for d in DIMS if A[i][d] != B[i][d]]
        row = [i, text, ", ".join(disagreed)]
        for d in DIMS:
            row += [A[i][d], B[i][d]]
        for d in DIMS:
            row.append("" if d in disagreed else A[i][d])  # pre-fill agreed dims
        row.append("")
        ws.append(row)

    last = len(disputed) + 1
    # highlight the final-decision cells for disagreed dimensions
    final_col_start = 3 + 2 * len(DIMS) + 1  # 1-indexed column of first final-decision col
    for row_idx, i in enumerate(disputed, start=2):
        disagreed = [d for d in DIMS if A[i][d] != B[i][d]]
        for d_idx, d in enumerate(DIMS):
            if d in disagreed:
                ws.cell(row=row_idx, column=final_col_start + d_idx).fill = yellow

    dv_sent = DataValidation(type="list", formula1='"positive,negative,neutral"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv_sent); ws.add_data_validation(dv_yn)
    # final decision columns: overall_sentiment, speaker_stance, is_sarcastic, is_natural
    from openpyxl.utils import get_column_letter
    c0 = final_col_start
    dv_sent.add(f"{get_column_letter(c0)}2:{get_column_letter(c0)}{last}")
    dv_sent.add(f"{get_column_letter(c0+1)}2:{get_column_letter(c0+1)}{last}")
    dv_yn.add(f"{get_column_letter(c0+2)}2:{get_column_letter(c0+2)}{last}")
    dv_yn.add(f"{get_column_letter(c0+3)}2:{get_column_letter(c0+3)}{last}")

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 60
    ws.column_dimensions["C"].width = 24
    for col_idx in range(4, len(cols) + 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = 15

    wb.save(OUT)
    print(f"Wrote {len(disputed)} disputed items (of {len(ids)} total) to {OUT}")
    print("Highlighted (yellow) cells under overall_sentiment/speaker_stance/"
          "is_sarcastic/is_natural are the ones the arbitrator needs to fill in "
          "(other final-decision cells are pre-filled with the already-agreed value "
          "for context and don't need to be touched).")
    dims_ct = {d: sum(1 for i in disputed if A[i][d] != B[i][d]) for d in DIMS}
    for d, c in dims_ct.items():
        print(f"  {d}: {c} items need arbitration")


if __name__ == "__main__":
    main()
