"""Refresh the five local summaries after a training stage, then record coverage."""

import csv
import numpy as np
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import platform
import subprocess
import sys

from probe_summary import ARCH, CONDS, DATA, OUT, PROBES, SEEDS, save


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def invalid_constant(value):
    raise ValueError(f"Non-finite JSON number {value}")


def load(path):
    return json.loads(path.read_text(), parse_constant=invalid_constant)


def coverage():
    primary = [f"{a}_seed{s}" for a in ARCH for s in SEEDS[:5]]
    paired = [f"{a}_{c}_seed{s}" for a in ("bert", "roberta") for c in CONDS for s in SEEDS]
    probes = [p.stem.removeprefix("intervention_") for p in sorted(PROBES.glob("*.csv"))]
    complete, missing = [], {}
    for name in primary + paired + ["vader"]:
        main = "e3_mitigation_preds" if name in paired else "preds_proba"
        folders = [main, "e4_preds", "e5_rq2_preds/mixed", "e5_rq2_preds/sarcasm"]
        folders.extend("e2_preds/" + p for p in probes)
        if name in paired:
            folders.append(main + "/test")
        absent = [d for d in folders if not (OUT / d / (name + ".csv")).is_file()]
        if absent:
            missing[name] = absent
        else:
            complete.append(name)
    return complete, missing


def validate(complete):
    sources = {
        "preds_proba": DATA / "intervention.csv",
        "e3_mitigation_preds": DATA / "intervention.csv",
        "e3_mitigation_preds/test": DATA / "final/test.csv",
        "e4_preds": OUT / "e4_natural_semeval_items.csv",
        "e5_rq2_preds/mixed": DATA / "mixed_sentiment.csv",
        "e5_rq2_preds/sarcasm": DATA / "filatova_sarcasm.csv",
    }
    for p in PROBES.glob("intervention_*.csv"):
        sources["e2_preds/" + p.stem.removeprefix("intervention_")] = p
    checked = 0
    for folder, source in sources.items():
        expected = rows(source)
        keys = [
            k for k in ("fact_id", "variant", "item_id", "id", "pair_id", "order") if k in expected[0]
        ]
        for name in complete:
            paired = any("_" + c + "_seed" in name for c in CONDS)
            if folder == "preds_proba" and paired:
                continue
            if folder.startswith("e3_") and not paired:
                continue
            path = OUT / folder / (name + ".csv")
            data = rows(path)
            assert len(data) == len(expected), path
            for i, (r, item) in enumerate(zip(data, expected)):
                assert int(r["row_id"]) == i and all(r[k] == item[k] for k in keys), path
            labels = ["positive", "negative", "neutral"]
            probs = np.array([[float(r["p_" + k]) for k in labels] for r in data])
            assert np.all((probs >= 0) & (probs <= 1)), path
            assert np.allclose(probs.sum(1), 1, atol=0.0011 if name == "vader" else 1e-5), path
            if name != "vader":
                assert [labels[i] for i in probs.argmax(1)] == [r["pred"] for r in data], path
            if (
                "_baseline_seed" in name
                and int(name.split("_seed")[-1]) in SEEDS[:5]
                and not folder.endswith("/test")
            ):
                other = "preds_proba" if folder == "e3_mitigation_preds" else folder
                original = OUT / other / (name.replace("_baseline", "") + ".csv")
                assert original.read_bytes() == path.read_bytes(), path
            checked += 1
    return checked


def main():
    for script in ("probe_summary.py", "e4_summary.py", "e5_summary.py"):
        subprocess.run([sys.executable, str(OUT / script)], cwd=DATA.parents[1], check=True)
    names = [
        "e1_finetuned_delta_pi",
        "e2_generalization_summary",
        "e3_control_mitigation",
        "e4_natural_conflict_results",
        "e5_rq2_human_ci",
    ]
    results = {name: load(OUT / (name + ".json")) for name in names}
    complete, missing = coverage()
    checked = validate(complete)
    finished = [load(p) for p in sorted((OUT / "completed").glob("*.json"))]
    if not missing:
        assert len(finished) == 65 and checked == 744
        assert all(v.get("local_status", v["status"]) == "complete" for v in results.values())
    inputs = list(PROBES.glob("*.*")) + list((OUT / "source_check").glob("*.xml"))
    inputs += [
        DATA / p
        for p in [
            "intervention.csv",
            "final/train.csv",
            "final/test.csv",
            "semeval_laptop.csv",
            "semeval_restaurant.csv",
            "filatova_sarcasm.csv",
            "mixed_sentiment.csv",
        ]
    ]
    inputs += list((DATA.parents[1] / "manual labeling").glob("*.xlsx"))
    inputs += [
        DATA.parents[1] / "filatova" / p for p in ["five_labels_plus_stars.xlsx", "sarcasm_lines.txt"]
    ]
    hashes = {str(p.relative_to(DATA.parents[1])): sha256(p.read_bytes()).hexdigest() for p in inputs}
    manifest = dict(
        updated_utc=datetime.now(timezone.utc).isoformat(),
        status="local_predictions_complete_api_deferred" if not missing else "partial",
        unique_fits_completed=len(finished),
        unique_fits_planned=65,
        validated_prediction_csvs=checked,
        reuse="The first five BERT and RoBERTa baselines serve both E1 and E3. These ten aliases are not independent replications.",
        training_runs=finished,
        test_set="123 aspect rows from 115 unique IDs. The file has 124 lines including the header.",
        source="Training modules in verified_source match the local Git index byte for byte. Retrieved from xinanli2001-cell/nlp at e7caa0143e186209bb3aca4ddf2403c7382b6eb0.",
        semeval_xml="Retrieved using the two DATASET_URLS in src/data/semeval_loader.py. CSV text preserved. Original XML conflict annotations checked before selection. For 47 laptop items the supplied CSV had already trimmed outer whitespace relative to XML. No other text differences.",
        base_model_snapshots={
            "bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        },
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            device="mps",
            packages={
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "vaderSentiment",
                    "spacy",
                )
            },
        ),
        design=dict(
            primary_seeds=SEEDS[:5],
            paired_seeds=SEEDS,
            epochs=5,
            batch=16,
            max_len=128,
            lr=2e-5,
            class_weights=[1, 13.7, 17],
            bootstrap_draws=10000,
            bootstrap_seed=20261204,
            sd_ddof=1,
        ),
        api=dict(
            status="deferred",
            new_requests=0,
            **{"response.model": []},
            note="No new responses. A requested model name or cache filename cannot establish the served checkpoint.",
            deferred_configurations=[
                "gpt-4o-2024-11-20",
                "gpt-4o-mini-2024-07-18",
                "gpt-4.1-2025-04-14",
                "gpt-5.5-2026-04-23 off",
                "gpt-5.5-2026-04-23 default",
                "o3-2025-04-16",
                "deepseek-v4-flash off",
                "deepseek-v4-flash default",
            ],
        ),
        summaries={k: v.get("status") for k, v in results.items()},
        complete_prediction_sets=complete,
        missing_prediction_folders=missing,
        input_sha256=hashes,
    )
    save("RUN_MANIFEST.json", manifest)
    print(
        manifest["status"],
        len(complete),
        "complete prediction sets including VADER,",
        len(missing),
        "pending",
    )


if __name__ == "__main__":
    main()
