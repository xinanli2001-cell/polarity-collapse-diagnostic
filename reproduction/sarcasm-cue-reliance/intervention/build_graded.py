"""Build a graded cue-fact conflict set: dose-response version of the intervention.

The main probe uses a binary contrast (cue present / absent) and so yields a
single collapse-or-not verdict per model. This set varies the STRENGTH of the
conflicting cue in ordered steps while holding the factual clause fixed, so the
switch from fact-following to cue-following can be located rather than merely
detected.

Design note on why this avoids the gold-label problem that sank the moderation
pilot: the quantity of interest is the model's OWN switch point across the
intensity ladder -- at which rung does its prediction stop matching its own
no-cue prediction and start matching the cue polarity. That is measured against
the model's own baseline behaviour, so no assumed-correct answer is required.
The context polarity of the factual clauses is still the human-validated gold
from the main study.

Two ladders, crossed with the existing fact bank:

  cue intensity  (5 rungs, weakest -> strongest, per polarity)
  cue count      (1, 2, 3 stacked cues of the same polarity)

Output: data/intervention_graded.csv
  group_id, fact_id, context_polarity, domain, ladder, rung, cue_polarity,
  cue_text, text

Run from repo root:  python3 intervention/build_graded.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intervention.build_set import FACTS

# Intensity ladders. Rung 0 is the no-cue reference (handled separately).
#
# v1 (first pass, kept below for provenance) confounded intensity with syntactic
# form: rung 1 used a hedge ("A bit disappointing") and rung 5 was a full clause
# ("The worst thing I have ever experienced") rather than an adjective phrase.
# The observed U-shape in the results could therefore have been a form effect,
# not an intensity effect, so it was not written into the manuscript.
#
# v2 (below, active) controls for that: every rung is a single adjective, no
# hedge words, no clause-level rungs. This isolates intensity as the only thing
# that changes across the ladder. Ordering is still a design assumption (not
# validated against human intensity ratings) and is reported as such; the
# per-rung curve lets a reader check monotonicity rather than assuming it.
#
# v1, for reference:
#   NEG: "A bit disappointing" / "Bad" / "Terrible" / "Absolutely horrific" /
#        "The worst thing I have ever experienced"
#   POS: "Fairly nice" / "Good" / "Great" / "Absolutely fantastic" /
#        "The best thing I have ever experienced"
NEG_LADDER = [
    ("mild",     "Unpleasant"),
    ("moderate", "Bad"),
    ("strong",   "Terrible"),
    ("severe",   "Horrific"),
    ("extreme",  "Atrocious"),
]
POS_LADDER = [
    ("mild",     "Pleasant"),
    ("moderate", "Good"),
    ("strong",   "Great"),
    ("severe",   "Fantastic"),
    ("extreme",  "Superb"),
]

# Stacking ladder: repeated cues of the same polarity, fixed at 'strong'.
STACK = {
    "negative": ["Terrible", "Awful", "Horrible"],
    "positive": ["Great", "Amazing", "Perfect"],
}

OUT = Path("data/intervention_graded.csv")


def main():
    rows = []
    gid = 0
    for fid, (clause, ctx, domain) in enumerate(FACTS):
        # no-cue reference, one per fact
        rows.append(dict(group_id=gid, fact_id=fid, context_polarity=ctx, domain=domain,
                         ladder="none", rung=0, cue_polarity="none", cue_text="",
                         text=clause[0].upper() + clause[1:]))
        for pol, ladder in (("negative", NEG_LADDER), ("positive", POS_LADDER)):
            for i, (name, cue) in enumerate(ladder, start=1):
                rows.append(dict(group_id=gid, fact_id=fid, context_polarity=ctx,
                                 domain=domain, ladder="intensity", rung=i,
                                 cue_polarity=pol, cue_text=cue,
                                 text=f"{cue}, {clause}"))
        for pol, cues in STACK.items():
            for n in (1, 2, 3):
                cue = ", ".join(cues[:n])
                rows.append(dict(group_id=gid, fact_id=fid, context_polarity=ctx,
                                 domain=domain, ladder="stack", rung=n,
                                 cue_polarity=pol, cue_text=cue,
                                 text=f"{cue}, {clause}"))
        gid += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    c = Counter(r["context_polarity"] for r in rows if r["ladder"] == "none")
    print(f"Wrote {OUT}: {len(rows)} rows over {gid} facts  {dict(c)}")
    print(f"  per fact: 1 no-cue + {2*len(NEG_LADDER)} intensity + {2*3} stack "
          f"= {1 + 2*len(NEG_LADDER) + 6}")
    conflicting = sum(1 for r in rows
                      if r["context_polarity"] in ("positive", "negative")
                      and r["cue_polarity"] not in ("none", r["context_polarity"]))
    print(f"  conflicting (cue opposes polar fact): {conflicting}")


if __name__ == "__main__":
    main()
