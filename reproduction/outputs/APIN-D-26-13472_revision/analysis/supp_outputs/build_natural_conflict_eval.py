"""Build the frozen, source-faithful SemEval natural-conflict evaluation set.

The input files are the checked-in aspect-level exports of SemEval-2014 Task 4.
This script only selects rows and adds metadata; it never edits review text.
Rows are first collapsed to one record per (domain, review text).  Reviews with
mixed positive/negative aspect labels are excluded, as are neutral-only reviews.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


NEGATIONS = {
    "not",
    "no",
    "never",
    "neither",
    "nor",
    "hardly",
    "barely",
    "without",
    "n't",
    "cannot",
}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def is_negation(word: str) -> bool:
    normalized = word.replace("’", "'")
    return normalized in NEGATIONS or normalized.endswith("n't")


def strong_cues(text: str, lexicon: dict[str, float]) -> list[dict[str, object]]:
    words = tokens(text)
    found: list[dict[str, object]] = []
    for index, word in enumerate(words):
        score = lexicon.get(word)
        if score is None or (abs(score) < 1.8):
            continue
        # A cue is rejected only when a negator occurs in its preceding
        # three-token window.  This retains the original text and avoids the
        # obvious "not great" lexical false positive.
        prior = words[max(0, index - 3) : index]
        if any(is_negation(item) for item in prior):
            continue
        found.append(
            {
                "word": word,
                "score": float(score),
                "polarity": "positive" if score >= 1.8 else "negative",
                "token_index": index,
                "initial": int(index < 5),
            }
        )
    return found


def read_xml_polarities(path: Path) -> dict[str, set[str]]:
    """Return all aspect polarities in the original XML, keyed by exact text."""
    result: dict[str, set[str]] = defaultdict(set)
    for sentence in ET.parse(path).getroot().iter("sentence"):
        text = sentence.findtext("text", default="").strip()
        if not text:
            continue
        for term in sentence.findall("./aspectTerms/aspectTerm"):
            polarity = term.attrib.get("polarity", "").strip().lower()
            if polarity in {"positive", "negative", "neutral", "conflict"}:
                result[text].add(polarity)
    return result


def read_domain(
    path: Path, domain: str, xml_polarities: dict[str, set[str]]
) -> tuple[list[dict[str, str]], int]:
    grouped: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = row["review"]
            key = text
            if key not in grouped:
                grouped[key] = {
                    "source_id": row.get("id", ""),
                    "text": text,
                    "aspects": [],
                    "sentiments": set(),
                }
            record = grouped[key]
            record["aspects"].append(row.get("aspect", ""))
            record["sentiments"].add(row.get("sentiment", "").strip().lower())

    rows: list[dict[str, str]] = []
    excluded_xml_conflict = 0
    for record in grouped.values():
        sentiments = record["sentiments"]
        if sentiments not in ({"positive"}, {"negative"}):
            continue
        # The generated CSV is a convenient aspect-level export, but the
        # original XML is the provenance check: the source marks some
        # aspectTerms explicitly as polarity="conflict"; those sentences are
        # ineligible even if the CSV export has no conflicting retained rows.
        xml_polarities_for_text = xml_polarities.get(str(record["text"]), set())
        if "conflict" in xml_polarities_for_text:
            excluded_xml_conflict += 1
            continue
        gold = next(iter(sentiments))
        rows.append(
            {
                "domain": domain,
                "source_id": str(record["source_id"]),
                "text": str(record["text"]),
                "aspect": "|".join(dict.fromkeys(str(x) for x in record["aspects"] if x)),
                "gold": gold,
                "source_aspects": "|".join(dict.fromkeys(str(x) for x in record["aspects"] if x)),
            }
        )
    return rows, excluded_xml_conflict


def build_rows(input_dir: Path, xml_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    analyzer = SentimentIntensityAnalyzer()
    selected: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for domain in ("laptop", "restaurant"):
        path = input_dir / f"semeval_{domain}.csv"
        xml_polarities = read_xml_polarities(xml_dir / f"{domain}.xml")
        source_rows, excluded_xml_conflict = read_domain(path, domain, xml_polarities)
        counts[domain]["polar_sentence_candidates"] = len(source_rows)
        counts[domain]["excluded_xml_polarity_conflict"] = excluded_xml_conflict
        for source in source_rows:
            cues = strong_cues(source["text"], analyzer.lexicon)
            reverse = [
                cue
                for cue in cues
                if cue["polarity"] == ("positive" if source["gold"] == "negative" else "negative")
            ]
            subset = "natural_conflict" if reverse else "conflict_free"
            counts[domain][subset] += 1
            if not reverse and subset != "conflict_free":
                continue
            # Keep all reverse cues for an item in a stable, inspectable form.
            selected.append(
                {
                    "item_id": f"{domain}_{source['source_id']}",
                    "text": source["text"],
                    "aspect": "overall",
                    "gold": source["gold"],
                    "domain": domain,
                    "subset": subset,
                    "initial": int(any(cue["initial"] for cue in reverse)),
                    "source_id": source["source_id"],
                    "source_aspects": source["source_aspects"],
                    "cue_word": "|".join(str(cue["word"]) for cue in reverse),
                    "cue_polarity": "|".join(str(cue["polarity"]) for cue in reverse),
                    "cue_score": "|".join(f"{float(cue['score']):.6g}" for cue in reverse),
                    "cue_token_index": "|".join(str(cue["token_index"]) for cue in reverse),
                    "cue_initial": "|".join(str(cue["initial"]) for cue in reverse),
                    "all_strong_positive": "|".join(
                        str(cue["word"]) for cue in cues if cue["polarity"] == "positive"
                    ),
                    "all_strong_negative": "|".join(
                        str(cue["word"]) for cue in cues if cue["polarity"] == "negative"
                    ),
                    "vader_compound": float(analyzer.polarity_scores(source["text"])["compound"]),
                }
            )
    selected.sort(key=lambda row: (str(row["domain"]), str(row["source_id"]), str(row["item_id"])))
    item_ids = [str(row["item_id"]) for row in selected]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("item_id is not unique after sentence deduplication")
    text_to_domains: dict[str, set[str]] = defaultdict(set)
    for row in selected:
        text_to_domains[str(row["text"])].add(str(row["domain"]))
    cross_domain_duplicate_texts = sum(len(domains) > 1 for domains in text_to_domains.values())
    for index, row in enumerate(selected):
        row["row_id"] = index
    meta = {
        "source_files": {
            domain: str(input_dir / f"semeval_{domain}.csv") for domain in ("laptop", "restaurant")
        },
        "rules": {
            "polar_labels": ["positive", "negative"],
            "mixed_aspect_sentences_excluded": True,
            "strong_vader_threshold": 1.8,
            "negation_window_tokens": 3,
            "initial_window_tokens": 5,
            "text_editing": False,
            "xml_provenance_check": "Any XML sentence containing aspectTerm polarity=conflict was excluded.",
        },
        "counts": {domain: dict(values) for domain, values in counts.items()},
        "n_selected": len(selected),
        "n_unique_item_ids": len(set(item_ids)),
        "cross_domain_duplicate_texts": cross_domain_duplicate_texts,
        "limitations": [
            "SemEval is aspect-level; this file keeps only sentences whose retained aspect labels are uniformly positive or uniformly negative, and independently excludes XML sentences marked polarity=conflict in the source XML.",
            "VADER lexical cues are a screening proxy, not a human annotation of sarcasm or pragmatic sentiment.",
            "Conflict-free controls are drawn from the same source exports but are not propensity-matched on length, aspect, or domain.",
        ],
    }
    return selected, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("sarcasm-cue-reliance/data"))
    parser.add_argument(
        "--xml-dir",
        type=Path,
        default=Path("outputs/APIN-D-26-13472_revision/analysis/supp_outputs/source_check"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/APIN-D-26-13472_revision/analysis/supp_outputs/e4_natural_semeval_items.csv"
        ),
    )
    parser.add_argument("--metadata", type=Path, default=None)
    args = parser.parse_args()
    rows, meta = build_rows(args.input_dir, args.xml_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_id",
        "item_id",
        "text",
        "aspect",
        "source_aspects",
        "gold",
        "domain",
        "subset",
        "initial",
        "source_id",
        "cue_word",
        "cue_polarity",
        "cue_score",
        "cue_token_index",
        "cue_initial",
        "all_strong_positive",
        "all_strong_negative",
        "vader_compound",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata_path = args.metadata or args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
