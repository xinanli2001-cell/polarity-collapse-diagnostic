"""Mine real factual clauses from reviews_all.csv to add ecological validity to
the lexical-intervention set (a naturalistic complement to the templated facts).

Strategy: take negative- and neutral-labelled reviews, sentence-split, keep
medium-length sentences that are not already dominated by a leading cue word, and
use them as 'facts' with context_polarity = the review's gold label. Then apply
the same cue injection as build_set.py.

This is noisier than the templated set (real sentences can carry their own
sentiment words), so it is stored and reported separately.

Output: data/intervention_natural.csv (same schema as data/intervention.csv)
"""
import csv, re, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collections import Counter
from intervention.build_set import CUES

random.seed(42)
LEADING_CUES = {w.lower() for ws in CUES.values() for w in ws} | {
    "great", "terrible", "awful", "amazing", "perfect", "horrible", "excellent",
    "wonderful", "fantastic", "love", "hate", "best", "worst", "good", "bad"}


def sentences(text):
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = s.strip()
        if s:
            yield s


def is_factual_enough(s):
    words = s.split()
    if not (5 <= len(words) <= 28):
        return False
    if words[0].lower().strip(",") in LEADING_CUES:
        return False
    return True


def main(max_per_class=25):
    rows = list(csv.DictReader(open("data/reviews_all.csv", encoding="utf-8-sig")))
    pool = {"negative": [], "neutral": []}
    seen = set()
    for r in rows:
        pol = r["sentiment"]
        if pol not in pool:
            continue
        for s in sentences(r["review"]):
            key = s.lower()
            if key in seen or not is_factual_enough(s):
                continue
            seen.add(key)
            pool[pol].append(s)
    facts = []
    for pol, sents in pool.items():
        random.shuffle(sents)
        for s in sents[:max_per_class]:
            facts.append((s, pol))
    random.shuffle(facts)

    out_rows = []
    for fid, (clause, ctx) in enumerate(facts):
        clause = clause[0].lower() + clause[1:] if clause[:1].isupper() else clause
        out_rows.append({"group_id": fid, "fact_id": fid, "context_polarity": ctx,
                         "variant": "none", "cue_polarity": "none", "cue_word": "",
                         "text": clause[0].upper() + clause[1:]})
        for cue_pol, words in CUES.items():
            for w in words:
                out_rows.append({"group_id": fid, "fact_id": fid, "context_polarity": ctx,
                                 "variant": f"{cue_pol}:{w.lower()}", "cue_polarity": cue_pol,
                                 "cue_word": w, "text": f"{w}, {clause}"})
    out = Path("data/intervention_natural.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader(); wr.writerows(out_rows)
    print(f"Wrote {out}: {len(out_rows)} rows from {len(facts)} mined real clauses")
    print(f"  context polarity of facts: {dict(Counter(c for _, c in facts))}")
    print(f"  example fact: \"{facts[0][0][:80]}\" ({facts[0][1]})")


if __name__ == "__main__":
    main()
