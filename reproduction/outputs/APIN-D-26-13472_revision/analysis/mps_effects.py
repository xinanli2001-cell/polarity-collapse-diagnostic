"""Recompute paired effects, Wilcoxon and TOST from the archived MPS results."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import t, wilcoxon


def holm(pvalues):
    adjusted = {}
    running = 0
    for rank, (key, p) in enumerate(sorted(pvalues.items(), key=lambda row: row[1])):
        running = min(1, max(running, (len(pvalues) - rank) * p))
        adjusted[key] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    effects = {}
    accuracy_tests = {}
    cue_tests = {}
    with ZipFile(args.archive) as archive:
        for key, name in (("bert", "BERT"), ("roberta", "RoBERTa")):
            records = json.loads(archive.read(f"round16/outputs/intervention/mitigation_stratified_{key}.json"))
            assert len(records["seeds"]) == 10
            stored = records["per_seed"]
            effects[name] = {}
            for metric in ("macro_cce", "macro_cr", "cond_macro_cce", "test_macro_f1"):
                base, augmented = [
                    np.array([run[metric] for run in stored[condition]])
                    for condition in ("baseline", "augmented")
                ]
                delta = augmented - base
                dof = len(delta) - 1
                estimate = float(delta.mean())
                se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
                level = 0.90 if metric == "test_macro_f1" else 0.95
                radius = t.ppf((1 + level) / 2, dof) * se
                raw_p = float(wilcoxon(delta).pvalue)
                if metric == "test_macro_f1":
                    accuracy_tests[f"{name} difference"] = raw_p
                    accuracy_tests[f"{name} TOST"] = float(
                        max(t.sf((estimate + 0.05) / se, dof),
                            t.cdf((estimate - 0.05) / se, dof))
                    )
                else:
                    cue_tests[f"{name} {metric}"] = raw_p
                effects[name][metric] = {
                    "baseline": float(base.mean()), "augmented": float(augmented.mean()),
                    "change": estimate, "ci": [estimate - radius, estimate + radius],
                    "confidence_level": level, "wilcoxon_p": raw_p,
                }
    result = {
        "effects": effects,
        "accuracy_holm_p": holm(accuracy_tests),
        "archived_cue_family_holm_p": holm(cue_tests),
    }
    assert round(result["accuracy_holm_p"]["BERT TOST"], 3) == 0.395
    assert round(result["accuracy_holm_p"]["RoBERTa TOST"], 3) == 0.488
    assert round(result["archived_cue_family_holm_p"]["BERT macro_cce"], 3) == 0.012
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
