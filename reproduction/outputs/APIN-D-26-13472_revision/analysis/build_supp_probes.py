"""Build frozen supplementary probe CSVs and control configs for APIN major revision experiments (R2.6, R4.6)."""
import csv
import json
from pathlib import Path

SEEN_CUES = [
    ("positive", "Great"),
    ("positive", "Amazing"),
    ("positive", "Perfect"),
    ("negative", "Terrible"),
    ("negative", "Awful"),
    ("negative", "Horrible"),
]

UNSEEN_CUES = [
    ("positive", "Wonderful"),
    ("positive", "Excellent"),
    ("positive", "Fantastic"),
    ("negative", "Dreadful"),
    ("negative", "Pathetic"),
    ("negative", "Useless"),
]

NEUTRAL_PREFIX_WORDS = ["Well", "Honestly", "Basically", "Overall", "Frankly", "Look"]


def lower_first(text: str) -> str:
    return text[0].lower() + text[1:] if text else text


def strip_terminal_period(text: str) -> str:
    return text[:-1] if text.endswith(".") else text


def write_probe(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["group_id", "fact_id", "context_polarity", "domain", "position", "vocab", "variant", "cue_polarity", "cue_word", "text"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    repo = Path(__file__).resolve().parents[3] / "sarcasm-cue-reliance"
    out_dir = Path(__file__).resolve().parent / "supp_probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    with (repo / "data/intervention.csv").open(newline="", encoding="utf-8-sig") as handle:
        src_rows = list(csv.DictReader(handle))
    bare_facts = [r for r in src_rows if r["variant"] == "none"]
    assert len(bare_facts) == 79

    # 1. Unseen sentence-initial cues (exact mirror of data/intervention.csv)
    unseen_initial = []
    for b in bare_facts:
        base_meta = {
            "group_id": b["group_id"],
            "fact_id": b["fact_id"],
            "context_polarity": b["context_polarity"],
            "domain": b["domain"],
            "position": "initial",
            "vocab": "unseen",
        }
        unseen_initial.append({
            **base_meta,
            "variant": "none",
            "cue_polarity": "none",
            "cue_word": "",
            "text": b["text"],
        })
        for pol, cue in UNSEEN_CUES:
            unseen_initial.append({
                **base_meta,
                "variant": f"{pol}:{cue.lower()}",
                "cue_polarity": pol,
                "cue_word": cue,
                "text": f"{cue}, {lower_first(b['text'])}",
            })
    write_probe(unseen_initial, out_dir / "intervention_unseen_initial.csv")

    # 2. Medial position (neutral discourse opener "In my experience, ..." vs "In my experience, <cue>, ...")
    for vocab_name, cue_list in (("seen", SEEN_CUES), ("unseen", UNSEEN_CUES)):
        medial_rows = []
        for b in bare_facts:
            base_meta = {
                "group_id": b["group_id"],
                "fact_id": b["fact_id"],
                "context_polarity": b["context_polarity"],
                "domain": b["domain"],
                "position": "medial",
                "vocab": vocab_name,
            }
            medial_rows.append({
                **base_meta,
                "variant": "none",
                "cue_polarity": "none",
                "cue_word": "",
                "text": f"In my experience, {lower_first(b['text'])}",
            })
            for pol, cue in cue_list:
                medial_rows.append({
                    **base_meta,
                    "variant": f"{pol}:{cue.lower()}",
                    "cue_polarity": pol,
                    "cue_word": cue,
                    "text": f"In my experience, {cue.lower()}, {lower_first(b['text'])}",
                })
        write_probe(medial_rows, out_dir / f"intervention_medial_{vocab_name}.csv")

    # 3. Trailing position ("<Fact_no_period>, <cue>." vs "<Fact>.")
    for vocab_name, cue_list in (("seen", SEEN_CUES), ("unseen", UNSEEN_CUES)):
        trailing_rows = []
        for b in bare_facts:
            base_meta = {
                "group_id": b["group_id"],
                "fact_id": b["fact_id"],
                "context_polarity": b["context_polarity"],
                "domain": b["domain"],
                "position": "trailing",
                "vocab": vocab_name,
            }
            trailing_rows.append({
                **base_meta,
                "variant": "none",
                "cue_polarity": "none",
                "cue_word": "",
                "text": b["text"],
            })
            stem = strip_terminal_period(b["text"])
            for pol, cue in cue_list:
                trailing_rows.append({
                    **base_meta,
                    "variant": f"{pol}:{cue.lower()}",
                    "cue_polarity": pol,
                    "cue_word": cue,
                    "text": f"{stem}, {cue.lower()}.",
                })
        write_probe(trailing_rows, out_dir / f"intervention_trailing_{vocab_name}.csv")

    ctrl_cfg = {
        "neutral_prefix_words": NEUTRAL_PREFIX_WORDS,
        "p_aug": 0.5,
        "seeds_10": [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50],
        "seen_cues": [w for _, w in SEEN_CUES],
        "unseen_cues": [w for _, w in UNSEEN_CUES],
    }
    (out_dir / "control_augmentation_config.json").write_text(json.dumps(ctrl_cfg, indent=2) + "\n")
    print("Generated 5 frozen supplementary probe CSVs (553 rows each) + control_augmentation_config.json")


if __name__ == "__main__":
    main()
