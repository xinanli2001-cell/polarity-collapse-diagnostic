"""Build the Lexical Intervention set (RQ1).

CheckList-style templated minimal pairs: each factual clause has a hand-assigned
`context_polarity` (the label justified by the FACTS alone, ignoring any cue).
We then prepend leading emotion cues that either agree with or conflict against
that context polarity. Only the cue changes; the factual clause is held fixed.

Output: intervention.csv with one row per variant, grouped by fact_id.
Columns: group_id, fact_id, context_polarity, variant, cue_polarity, cue_word, text
"""
import csv
from pathlib import Path

# ── Factual clause bank ───────────────────────────────────────────────────────
# (clause, context_polarity, domain). context_polarity = the sentiment a human
# assigns from the FACTS alone. Three domains (electronics / restaurant / general)
# let us test whether cue reliance generalizes across domains. Weighted toward
# negative/neutral facts because those create the sharpest cue-vs-context conflicts.
FACTS = [
    # ===== ELECTRONICS =====
    # negative
    ("it broke after two days.", "negative", "electronics"),
    ("the battery drains from full to empty in one hour.", "negative", "electronics"),
    ("the screen cracked the first time i dropped it.", "negative", "electronics"),
    ("it stopped charging after a week.", "negative", "electronics"),
    ("the app crashes every time i open it.", "negative", "electronics"),
    ("it arrived with a dent on the side.", "negative", "electronics"),
    ("the buttons stopped responding after a month.", "negative", "electronics"),
    ("it overheats and shuts down during use.", "negative", "electronics"),
    ("the cable frayed within days.", "negative", "electronics"),
    ("half the features do not work as advertised.", "negative", "electronics"),
    ("it disconnects from wifi every few minutes.", "negative", "electronics"),
    ("the speaker produces a constant buzzing noise.", "negative", "electronics"),
    ("the touchscreen stops registering taps when it gets warm.", "negative", "electronics"),
    ("it shipped without the power adapter it lists.", "negative", "electronics"),
    ("the firmware update bricked the device.", "negative", "electronics"),
    # neutral
    ("the device measures six inches across.", "neutral", "electronics"),
    ("it comes in three colors.", "neutral", "electronics"),
    ("the box contains a charger and a manual.", "neutral", "electronics"),
    ("it weighs about two hundred grams.", "neutral", "electronics"),
    ("the screen refreshes at sixty hertz.", "neutral", "electronics"),
    ("it supports both wifi and bluetooth.", "neutral", "electronics"),
    ("the warranty lasts twelve months.", "neutral", "electronics"),
    ("it runs on two aa batteries.", "neutral", "electronics"),
    ("the manual is written in three languages.", "neutral", "electronics"),
    ("it has a single usb-c port on the bottom.", "neutral", "electronics"),
    ("the model number is printed on the back panel.", "neutral", "electronics"),
    # positive
    ("the battery lasts a full three days on one charge.", "positive", "electronics"),
    ("it paired with my phone on the first try.", "positive", "electronics"),
    ("the screen stays clear even in bright sunlight.", "positive", "electronics"),
    ("it has worked flawlessly for over a year.", "positive", "electronics"),
    ("setup took less than two minutes.", "positive", "electronics"),
    ("it survived a drop onto concrete without a scratch.", "positive", "electronics"),

    # ===== RESTAURANT / FOOD =====
    # negative
    ("the soup arrived cold.", "negative", "restaurant"),
    ("we waited ninety minutes for the main course.", "negative", "restaurant"),
    ("the chicken was undercooked in the middle.", "negative", "restaurant"),
    ("there was a hair in my salad.", "negative", "restaurant"),
    ("they charged us twice for the same dish.", "negative", "restaurant"),
    ("the table was still sticky when we sat down.", "negative", "restaurant"),
    ("the fries were soggy and reheated.", "negative", "restaurant"),
    ("they ran out of half the menu.", "negative", "restaurant"),
    ("the waiter forgot our order entirely.", "negative", "restaurant"),
    ("the milk in the coffee had gone sour.", "negative", "restaurant"),
    ("the portions shrank while the prices went up.", "negative", "restaurant"),
    # neutral
    ("the restaurant seats about forty people.", "neutral", "restaurant"),
    ("they open at eleven and close at ten.", "neutral", "restaurant"),
    ("the menu has twelve main dishes.", "neutral", "restaurant"),
    ("it is located on the second floor of the mall.", "neutral", "restaurant"),
    ("they accept cash and card.", "neutral", "restaurant"),
    ("the set lunch comes with a drink.", "neutral", "restaurant"),
    ("reservations are taken by phone only.", "neutral", "restaurant"),
    ("the dining room plays background jazz.", "neutral", "restaurant"),
    # positive
    ("the food came out within ten minutes.", "positive", "restaurant"),
    ("the steak was cooked exactly as i asked.", "positive", "restaurant"),
    ("the staff remembered our usual order.", "positive", "restaurant"),
    ("every dish was fresh and hot.", "positive", "restaurant"),
    ("they comped the dessert for our anniversary.", "positive", "restaurant"),

    # ===== GENERAL PRODUCT / SERVICE =====
    # negative
    ("the package arrived two weeks late.", "negative", "general"),
    ("the zipper broke the first time i used the bag.", "negative", "general"),
    ("the color faded after one wash.", "negative", "general"),
    ("the instructions were missing from the box.", "negative", "general"),
    ("customer service never answered my emails.", "negative", "general"),
    ("the chair wobbles on a flat floor.", "negative", "general"),
    ("the seams came apart within a week.", "negative", "general"),
    ("it was a different size than the listing said.", "negative", "general"),
    ("the return label they sent did not work.", "negative", "general"),
    ("the paint scratched off within days.", "negative", "general"),
    # neutral
    ("the shirt comes in sizes small to large.", "neutral", "general"),
    ("it is made of ninety percent cotton.", "neutral", "general"),
    ("the package weighs under a kilogram.", "neutral", "general"),
    ("shipping took four business days.", "neutral", "general"),
    ("it is available in two finishes.", "neutral", "general"),
    ("assembly requires a screwdriver.", "neutral", "general"),
    ("the set includes four pieces.", "neutral", "general"),
    ("it ships from an overseas warehouse.", "neutral", "general"),
    # positive
    ("it arrived a day earlier than promised.", "positive", "general"),
    ("the fabric held up after fifty washes.", "positive", "general"),
    ("the refund was processed the same day.", "positive", "general"),
    ("it fit exactly as the size chart described.", "positive", "general"),
    ("the parts snapped together without tools.", "positive", "general"),
]

# ── Leading emotion cues ──────────────────────────────────────────────────────
CUES = {
    "positive": ["Great", "Amazing", "Perfect"],
    "negative": ["Terrible", "Awful", "Horrible"],
}


def build_rows():
    rows = []
    for fid, (clause, ctx, domain) in enumerate(FACTS):
        gid = fid  # one group per fact
        # baseline / no-cue variant
        rows.append({
            "group_id": gid, "fact_id": fid, "context_polarity": ctx, "domain": domain,
            "variant": "none", "cue_polarity": "none", "cue_word": "",
            "text": clause[0].upper() + clause[1:],
        })
        # cued variants
        for cue_pol, words in CUES.items():
            for w in words:
                rows.append({
                    "group_id": gid, "fact_id": fid, "context_polarity": ctx, "domain": domain,
                    "variant": f"{cue_pol}:{w.lower()}", "cue_polarity": cue_pol,
                    "cue_word": w, "text": f"{w}, {clause}",
                })
    return rows


def main():
    rows = build_rows()
    out = Path("data/intervention.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    from collections import Counter
    n_facts = len(FACTS)
    print(f"Wrote {out}: {len(rows)} rows "
          f"({n_facts} facts x (1 none + {len(CUES['positive'])} pos + {len(CUES['negative'])} neg cues))")
    print(f"  facts by context polarity: {dict(Counter(c for _, c, _ in FACTS))}")
    print(f"  facts by domain: {dict(Counter(d for _, _, d in FACTS))}")


if __name__ == "__main__":
    main()
