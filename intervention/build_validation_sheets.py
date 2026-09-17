"""Step 2 of the Applied Intelligence rigor upgrade: expanded, anonymized
utterance-validation sheets for non-author blind annotation.

Design (see plan Step 2 / Gate 0, and the round-6 committee addendum that
motivated it):
  - ALL 156 conflicting items (52 polar facts x 3 opposite-polarity cues)
    -- the full set audited in the manuscript, not a 15% sample.
  - ALL 52 no-cue reference items (one per polar fact).
  - 52 same-polarity-cue items (one randomly chosen same-polarity cue per
    polar fact) -- lets the later analysis check whether CONFLICT
    specifically drives sarcasm/unnaturalness judgments, versus the mere
    presence of any leading cue.
  Total = 260 items.

Anonymization:
  - Each item gets an opaque random hex token, independent of fact_id or
    variant (the OLD id scheme "{fact_id}_{variant}" leaked the cue word
    directly in the id string -- fixed here).
  - The real fact_id/variant/context_polarity/cue_polarity/domain mapping
    is written ONLY to annotation/_validation_key_PRIVATE.csv, which is
    gitignored and must never be shared with annotators.
  - Each annotator gets an INDEPENDENTLY shuffled order (different random
    seed per annotator, not the same shuffle handed to both), split into
    two ~130-item batches so there's a natural rest point.

Run from repo root: python3 intervention/build_validation_sheets.py
Pilot/dry-run (synthetic placeholder text, not real materials, written to
a separate folder, never mixed with real annotator output):
    python3 intervention/build_validation_sheets.py --pilot

NOTE: do not hand the generated sheets to annotators until Gate 0 (ethics
sign-off, see the project plan) has cleared. Running this script only
builds files locally; it does not send or publish anything.
"""
from __future__ import annotations
import csv
import random
import secrets
import sys
from pathlib import Path
from collections import defaultdict

import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path("annotation")
ANNOTATORS = ["A", "B"]
N_BATCHES = 2


def _token(used: set[str]) -> str:
    tok = secrets.token_hex(4)
    while tok in used:
        tok = secrets.token_hex(4)
    used.add(tok)
    return tok


def build_item_pool(rows: list[dict]) -> list[dict]:
    by_fact = defaultdict(dict)
    for r in rows:
        by_fact[r["fact_id"]].setdefault(r["cue_polarity"], []).append(r)

    polar_facts = [fid for fid, g in by_fact.items()
                   if g["none"][0]["context_polarity"] in ("positive", "negative")]

    items = []
    for fid in polar_facts:
        g = by_fact[fid]
        ctx_pol = g["none"][0]["context_polarity"]
        opposite = "negative" if ctx_pol == "positive" else "positive"
        same = ctx_pol

        items.append(g["none"][0])          # no-cue reference
        items.extend(g[opposite])            # all 3 conflicting cues
        items.append(random.choice(g[same]))  # 1 same-polarity cue

    return items


def anonymize(items: list[dict]) -> tuple[list[dict], list[dict]]:
    public, private, used = [], [], set()
    for r in items:
        tok = _token(used)
        public.append({"id": tok, "text": r["text"]})
        private.append({
            "id": tok, "fact_id": r["fact_id"], "variant": r["variant"],
            "context_polarity": r["context_polarity"],
            "cue_polarity": r["cue_polarity"], "cue_word": r["cue_word"],
            "domain": r["domain"],
        })
    return public, private


def write_sheet(items: list[dict], path: Path) -> None:
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "validation"
    cols = ["id", "text", "overall_sentiment", "speaker_stance", "is_sarcastic", "is_natural", "notes"]
    ws.append(cols)
    for it in items:
        ws.append([it["id"], it["text"], "", "", "", "", ""])
    last = len(items) + 1
    dv_sent = DataValidation(type="list", formula1='"positive,negative,neutral"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv_sent); ws.add_data_validation(dv_yn)
    dv_sent.add(f"C2:C{last}"); dv_sent.add(f"D2:D{last}")
    dv_yn.add(f"E2:E{last}"); dv_yn.add(f"F2:F{last}")
    ws.column_dimensions["A"].width = 14; ws.column_dimensions["B"].width = 70
    for c in "CDEFG": ws.column_dimensions[c].width = 17
    wb.save(path)


def run(rows: list[dict], out_dir: Path, expected_n: int | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_items = build_item_pool(rows)
    if expected_n is not None:
        assert len(raw_items) == expected_n, (
            f"expected {expected_n} items, got {len(raw_items)}")

    public_items, private_key = anonymize(raw_items)

    with (out_dir / "_validation_key_PRIVATE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fact_id", "variant",
                                           "context_polarity", "cue_polarity",
                                           "cue_word", "domain"])
        w.writeheader()
        w.writerows(private_key)

    for i, ann in enumerate(ANNOTATORS):
        order = public_items[:]
        random.Random(1000 + i).shuffle(order)  # different order per annotator
        batch_size = -(-len(order) // N_BATCHES)
        for b in range(N_BATCHES):
            chunk = order[b * batch_size:(b + 1) * batch_size]
            write_sheet(chunk, out_dir / f"validation_annotator{ann}_batch{b+1}.xlsx")

    print(f"Wrote {len(public_items)} anonymized items x {len(ANNOTATORS)} "
          f"annotators x {N_BATCHES} batches to {out_dir}/")
    print(f"Private id->fact mapping: {out_dir}/_validation_key_PRIVATE.csv "
          f"(gitignored, do NOT share with annotators)")


def main() -> None:
    random.seed(7)
    pilot = "--pilot" in sys.argv

    if pilot:
        # Synthetic placeholder facts, unrelated to the real fact bank,
        # just to exercise the pipeline end to end.
        rows = []
        placeholder_facts = [
            ("p0", "negative", "The delivery arrived three days late."),
            ("p1", "positive", "The battery lasted the entire trip."),
        ]
        for fid, ctx, base_text in placeholder_facts:
            rows.append({"fact_id": fid, "variant": "none", "context_polarity": ctx,
                         "cue_polarity": "none", "cue_word": "", "domain": "pilot",
                         "text": base_text})
            for pol, words in (("positive", ["Great", "Amazing", "Perfect"]),
                                ("negative", ["Terrible", "Awful", "Horrible"])):
                for w in words:
                    rows.append({"fact_id": fid, "variant": f"{pol}:{w.lower()}",
                                 "context_polarity": ctx, "cue_polarity": pol,
                                 "cue_word": w, "domain": "pilot",
                                 "text": f"{w}, {base_text[0].lower()}{base_text[1:]}"})
        run(rows, OUT / "_pilot_test", expected_n=2 * (1 + 3 + 1))
    else:
        rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
        run(rows, OUT, expected_n=260)


if __name__ == "__main__":
    main()
