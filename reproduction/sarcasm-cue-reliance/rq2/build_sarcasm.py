"""Build an RQ2 sarcasm evaluation set from the Filatova SarcasmAmazonReviewsCorpus,
WITHOUT needing to unrar the review archives.

Join:
  sarcasm_lines.txt  (id -> sarcastic utterance text, extracted by MTurk annotators)
  five_labels_plus_stars.xlsx (id -> Type ironic/regular, Stars 1-5)

Gold sentiment from author star rating: 1-2 -> negative, 3 -> neutral, 4-5 -> positive.
This is the AUTHOR-INTENDED sentiment; on sarcastic text the surface wording often
contradicts it, which is exactly what RQ2 probes.

Output: data/filatova_sarcasm.csv (id, text, stars, gold_sentiment)
"""
import csv, re
from pathlib import Path
import openpyxl

FIL = Path(__file__).resolve().parent.parent.parent / "filatova"

# The Filatova ReadMe warns the corpus contains reviews some may find offensive.
# We remove items flagged by this conservative adult/profanity screen so the set
# is safe to hand to human annotators and appropriate for publication.
OFFENSIVE = re.compile(
    r"(\bdicks?\b|penis|crotch|dildo|vibrator|\bporn|orgasm|masturbat|genital|"
    r"nipple|\bcondom|\bnsfw\b|\bfuck|\bshit|\bcunt\b|\bpussy|erotic|\banal\b|"
    r"\bsex\b|sexual|\bsexy\b|butt\s*plug)", re.I)


def stars_to_sentiment(stars: int) -> str:
    return "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"


def load_texts():
    texts = {}
    for line in open(FIL / "sarcasm_lines.txt", encoding="utf-8-sig"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        rid, text = parts
        texts[rid.strip()] = text.strip().strip('"')
    return texts


def load_stars():
    wb = openpyxl.load_workbook(FIL / "five_labels_plus_stars.xlsx", read_only=True)
    ws = wb.worksheets[0]
    meta = {}
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        typ, fid, stars = row[0], row[1], row[2]
        if fid is None:
            continue
        try:
            s = int(stars)
        except (TypeError, ValueError):
            continue
        meta[str(fid).strip()] = (str(typ).strip(), s)
    return meta


def main():
    texts, meta = load_texts(), load_stars()
    rows = []
    n_offensive = 0
    for rid, text in texts.items():
        if rid in meta and meta[rid][0] == "ironic":
            stars = meta[rid][1]
            if len(text.split()) < 3:
                continue
            if OFFENSIVE.search(text):
                n_offensive += 1
                continue
            rows.append({"id": rid, "text": text, "stars": stars,
                         "gold_sentiment": stars_to_sentiment(stars)})
    out = Path("data/filatova_sarcasm.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "stars", "gold_sentiment"])
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    dist = Counter(r["gold_sentiment"] for r in rows)
    sdist = Counter(r["stars"] for r in rows)
    print(f"Wrote {out}: {len(rows)} sarcastic reviews with joined stars "
          f"(removed {n_offensive} flagged offensive/adult)")
    print(f"  gold sentiment (from stars): {dict(dist)}")
    print(f"  star distribution: {dict(sorted(sdist.items()))}")
    print(f"  joined {len(rows)} / {len(texts)} sarcasm_lines (rest: not ironic-typed or unmatched id)")


if __name__ == "__main__":
    main()
