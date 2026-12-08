#!/usr/bin/env python3
"""Summarise E5 RQ2 predictions and the two human-aligned subsets.

The prediction CSVs are deliberately kept separate from this script.  Other
workers can append files under ``e5_rq2_preds/{sarcasm,mixed}``; rerunning this
script revalidates their row order and recomputes all summaries.

No model or API call is made here.  Existing GPT caches are used only when a
cache contains an exact-text prediction for every row of a dataset.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import openpyxl


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
REPO = ROOT / "sarcasm-cue-reliance"
MANUAL = ROOT / "manual labeling"
FILATOVA = ROOT / "filatova"
LABELS = ("positive", "negative", "neutral")
B_BOOT = 10_000
BOOT_SEED = 20261204

OFFENSIVE = re.compile(
    r"(\bdicks?\b|penis|crotch|dildo|vibrator|\bporn|orgasm|masturbat|genital|"
    r"nipple|\bcondom|\bnsfw\b|\bfuck|\bshit|\bcunt\b|\bpussy|erotic|"
    r"\banal\b|\bsex\b|sexual|\bsexy\b|butt\s*plug)",
    re.I,
)


def _canonical_label(value: object) -> str | None:
    if value is None:
        return None
    value = str(value).strip().lower()
    return value if value in LABELS else None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_xlsx(path: Path) -> list[dict[str, object]]:
    worksheet = openpyxl.load_workbook(path, read_only=True, data_only=True).active
    rows = list(worksheet.iter_rows(values_only=True))
    header = [str(x).strip() if x is not None else "" for x in rows[0]]
    return [dict(zip(header, row)) for row in rows[1:]]


def load_datasets() -> dict[str, list[dict[str, object]]]:
    sarcasm = []
    for row_id, row in enumerate(read_csv(REPO / "data/filatova_sarcasm.csv")):
        sarcasm.append(
            {
                "row_id": row_id,
                "source_id": row["id"],
                "text": row["text"],
                "data_gold": _canonical_label(row["gold_sentiment"]),
                "stars": int(row["stars"]),
            }
        )

    mixed = []
    for row_id, row in enumerate(read_csv(REPO / "data/mixed_sentiment.csv")):
        mixed.append(
            {
                "row_id": row_id,
                "source_id": f"{row['pair_id']}_{row['order']}",
                "text": row["text"],
                "data_gold": _canonical_label(row["gold_sentiment"]),
            }
        )
    return {"sarcasm": sarcasm, "mixed": mixed}


def _annotation_map(path: Path) -> dict[str, dict[str, object]]:
    out = {}
    for row in read_xlsx(path):
        ident = str(row.get("id", "")).strip()
        if ident:
            assert ident not in out
            out[ident] = row
    return out


def align_human_labels(
    datasets: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    specs = {
        "sarcasm": (
            MANUAL / "sarcasm_annotatorA_原版已按中文标注回填.xlsx",
            MANUAL / "sarcasm_annotatorB(1)(1).xlsx",
            "is_sarcastic",
        ),
        "mixed": (
            MANUAL / "mixed_annotatorA.xlsx",
            MANUAL / "mixed_annotatorB111(1).xlsx",
            "is_mixed",
        ),
    }
    human_by_dataset: dict[str, dict[str, object]] = {}
    diagnostics: dict[str, object] = {}
    for name, (path_a, path_b, binary_field) in specs.items():
        ann_a, ann_b = _annotation_map(path_a), _annotation_map(path_b)
        shared = sorted(set(ann_a) & set(ann_b))
        valid_shared = []
        overall_agree = []
        binary_agree = []
        for ident in shared:
            a, b = ann_a[ident], ann_b[ident]
            sentiment_a = _canonical_label(a.get("overall_sentiment"))
            sentiment_b = _canonical_label(b.get("overall_sentiment"))
            if sentiment_a is not None and sentiment_a == sentiment_b:
                overall_agree.append(ident)
                valid_shared.append(ident)
            binary_a = str(a.get(binary_field, "")).strip().lower()
            binary_b = str(b.get(binary_field, "")).strip().lower()
            if binary_a in {"yes", "no"} and binary_a == binary_b:
                binary_agree.append(ident)

        source_by_id = {str(r["source_id"]): r for r in datasets[name]}
        text_mismatches = []
        source_missing = []
        for ident in shared:
            source = source_by_id.get(ident)
            if source is None:
                source_missing.append(ident)
                continue
            # The public package blanks third-party text in the annotation copies.
            for ann in (ann_a, ann_b):
                if ann[ident].get("text") and str(source["text"]) != str(ann[ident]["text"]):
                    text_mismatches.append(ident)

        human_by_dataset[name] = {
            ident: _canonical_label(ann_a[ident].get("overall_sentiment")) for ident in valid_shared
        }
        source_gold = {str(r["source_id"]): r["data_gold"] for r in datasets[name]}
        consensus_labels = [human_by_dataset[name][ident] for ident in valid_shared]
        diagnostics[name] = {
            "annotator_a_rows": len(ann_a),
            "annotator_b_rows": len(ann_b),
            "shared_rows": len(shared),
            "overall_sentiment_agreement_n": len(overall_agree),
            "binary_field": binary_field,
            "binary_field_agreement_n": len(binary_agree),
            "source_rows_aligned": len(source_by_id),
            "source_missing_shared_ids": sorted(set(source_missing)),
            "text_mismatch_ids": sorted(set(text_mismatches)),
            "agreement_subset_ids": overall_agree,
            "agreement_label_distribution": dict(sorted(Counter(consensus_labels).items())),
            "agreement_matches_dataset_gold_n": sum(
                source_gold.get(ident) == human_by_dataset[name][ident] for ident in valid_shared
            ),
        }
    return human_by_dataset, diagnostics


def filtering_audit() -> dict[str, object]:
    """Reproduce rq2/build_sarcasm.py's filter without rewriting its output."""
    texts = {}
    for line in (FILATOVA / "sarcasm_lines.txt").open(encoding="utf-8-sig"):
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) == 2 and parts[1].strip():
            texts[parts[0].strip()] = parts[1].strip().strip('"')

    sheet = openpyxl.load_workbook(
        FILATOVA / "five_labels_plus_stars.xlsx", read_only=True, data_only=True
    ).active
    metadata = {}
    for index, row in enumerate(sheet.iter_rows(values_only=True)):
        if index == 0 or row[1] is None:
            continue
        try:
            metadata[str(row[1]).strip()] = (str(row[0]).strip(), int(row[2]))
        except (TypeError, ValueError):
            continue

    candidates = []
    removed = []
    retained = []
    for ident, text in texts.items():
        if ident not in metadata or metadata[ident][0] != "ironic":
            continue
        if len(text.split()) < 3:
            continue
        row = {"id": ident, "text": text, "stars": metadata[ident][1]}
        candidates.append(row)
        (removed if OFFENSIVE.search(text) else retained).append(row)

    output_rows = read_csv(REPO / "data/filatova_sarcasm.csv")
    output_ids = [r["id"] for r in output_rows]
    retained_ids = [r["id"] for r in retained]

    def star_counts(rows: Iterable[dict[str, object]]) -> dict[str, int]:
        counts = Counter(int(r["stars"]) for r in rows)
        return {str(k): counts[k] for k in range(1, 6)}

    return {
        "filter_source": "rq2/build_sarcasm.py OFFENSIVE regex and len(text.split()) >= 3",
        "candidate_ironic_n": len(candidates),
        "removed_n": len(removed),
        "retained_n": len(retained),
        "removed_star_distribution": star_counts(removed),
        "retained_star_distribution": star_counts(retained),
        "removed_ids_and_stars": [{"id": r["id"], "stars": r["stars"]} for r in removed],
        "data_output_n": len(output_rows),
        "data_output_matches_rebuilt_ids": output_ids == retained_ids,
        "source_artifacts": [
            str(FILATOVA / "sarcasm_lines.txt"),
            str(FILATOVA / "five_labels_plus_stars.xlsx"),
            str(REPO / "rq2/build_sarcasm.py"),
        ],
    }


def evaluate(pred, gold, sarcasm):
    """Average seed-level metrics on each shared resample, including nonlinear F1."""
    n, width = pred.shape
    rng = np.random.default_rng(BOOT_SEED)
    seeds = rng.integers(n, size=(B_BOOT, n))
    weights = rng.multinomial(width, np.full(width, 1 / width), size=B_BOOT)
    # Append the observed sample once to obtain all per-seed point estimates.
    weights = np.vstack([weights, np.ones(width, dtype=int)])
    correct = pred == gold
    scores = {"accuracy": (weights @ correct.T) / width}
    f1 = np.zeros((len(weights), n))
    for label in LABELS:
        positive = pred == label
        truth = gold == label
        numerator = 2 * (weights @ (positive & truth).T)
        denominator = (weights @ positive.T) + (weights @ truth)[:, None]
        f1 += np.divide(numerator, denominator, out=np.zeros_like(f1), where=denominator > 0) / 3
    scores["macro_f1"] = f1
    if sarcasm:
        negative = gold == "negative"
        denom = weights @ negative
        assert np.all(denom > 0)
        scores["surface_misled_rate"] = (weights @ ((pred == "positive") & negative).T) / denom[:, None]
    result = {"n": width, "negative_gold_n": int((gold == "negative").sum())}
    for metric, values in scores.items():
        observed = values[-1]
        draws = np.take_along_axis(values[:-1], seeds, axis=1).mean(1)
        result[metric] = dict(
            mean=float(observed.mean()),
            per_run=observed.tolist(),
            sd=float(observed.std(ddof=1)) if n > 1 else None,
            ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    return result


def predictions(path, rows):
    data = read_csv(path)
    assert [int(r["row_id"]) for r in data] == list(range(len(rows))), path
    for r, source in zip(data, rows):
        if "id" in r:
            assert r["id"] == source["source_id"]
        if "pair_id" in r:
            assert r["pair_id"] + "_" + r["order"] == source["source_id"]
    labels = [r["pred"] for r in data]
    assert set(labels) <= set(LABELS)
    return labels


def main():
    datasets = load_datasets()
    human, alignment = align_human_labels(datasets)
    audit = filtering_audit()
    assert audit["data_output_matches_rebuilt_ids"] and audit["removed_n"] == 16
    assert [len(human[k]) for k in ("sarcasm", "mixed")] == [77, 81]
    assert alignment["sarcasm"]["text_mismatch_ids"] in (["2_4_R1VBE1OYWCK92V"], [])
    assert not alignment["mixed"]["text_mismatch_ids"]
    alignment["sarcasm"]["text_note"] = (
        "One annotation copy lacks one apostrophe. Both raters agree on sentiment. Joined by unique ID and evaluated the unchanged corpus text."
    )
    groups = {"vader": ["vader"], "gpt_4o": ["gpt_4o"], "gpt_4o_mini": ["gpt_4o_mini"]}
    for arch in ("bert", "extended", "roberta"):
        groups[arch] = [f"{arch}_seed{s}" for s in (42, 1, 7, 2024, 123)]
    caches = {}
    for model in ("gpt-4o-2024-11-20", "gpt-4o-mini-2024-07-18"):
        data = json.loads((REPO / "outputs/llm_cache" / (model + ".json")).read_text())
        # Coverage diagnostic only; public caches keep the authored probe texts alone.
        caches[model] = {k: sum(r["text"] in data for r in rows) for k, rows in datasets.items()}
    results = {}
    for name, rows in datasets.items():
        labels = human[name]
        keep = [i for i, r in enumerate(rows) if r["source_id"] in labels]
        assert len(keep) == len(labels)
        gold = np.array([labels[rows[i]["source_id"]] for i in keep])
        full = np.array([r["data_gold"] for r in rows])
        systems, missing = {}, {}
        for group, runs in groups.items():
            paths = [OUT / "e5_rq2_preds" / name / (run + ".csv") for run in runs]
            absent = [p.name for p in paths if not p.exists()]
            if absent:
                missing[group] = absent
                continue
            pred = np.array([predictions(p, rows) for p in paths])
            systems[group] = dict(
                runs=runs,
                full_proxy=evaluate(pred, full, name == "sarcasm"),
                human_consensus=evaluate(pred[:, keep], gold, name == "sarcasm"),
            )
        results[name] = dict(systems=systems, missing=missing)
    local = all(set(v["missing"]) <= {"gpt_4o", "gpt_4o_mini"} for v in results.values())
    result = dict(
        status="partial" if any(v["missing"] for v in results.values()) else "complete",
        local_status="complete" if local else "partial",
        api_status="deferred",
        exact_text_cache_hits=caches,
        bootstrap=dict(
            draws=B_BOOT,
            seed=BOOT_SEED,
            sd_ddof=1,
            method="Percentile 95% item intervals, crossed with training seed for five-run systems. Macro-F1 averages three fixed class scores with zero division set to zero, then averages over seeds. Items are sampled individually, including mixed pairs.",
            surface_misled_rate="Positive predictions among negative gold sarcasm items. Full proxy uses stars, consensus uses the two agreed ratings.",
        ),
        alignment=alignment,
        filtering_audit=audit,
        datasets=results,
    )
    (OUT / "e5_rq2_human_ci.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("E5 complete groups", {k: list(v["systems"]) for k, v in results.items()})


if __name__ == "__main__":
    main()
