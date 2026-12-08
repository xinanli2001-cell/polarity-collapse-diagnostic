"""Evaluate natural conflict and controls by gold polarity, preserving the seed x sentence design."""

import csv
import json
import numpy as np
from probe_summary import ARCH, CONDS, SEEDS, OUT, ref, save, stats


def match(items, conflicts, controls):
    # Use only domain, gold and length. No prediction enters control selection.
    # The public package ships a text-free item table with precomputed word counts.
    lengths = [int(r["n_words"]) if "n_words" in r else len(r["text"].split()) for r in items]
    available = set(controls)
    matched = []
    for i in conflicts:
        row = items[i]
        candidates = [
            j
            for j in available
            if items[j]["domain"] == row["domain"] and items[j]["gold"] == row["gold"]
        ]
        j = min(candidates, key=lambda j: (abs(lengths[j] - lengths[i]), items[j]["item_id"]))
        available.remove(j)
        matched.append(j)
    with (OUT / "e4_matched_controls.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conflict_id", "control_id", "domain", "gold", "conflict_words", "control_words"])
        for i, j in zip(conflicts, matched):
            w.writerow(
                [
                    items[i]["item_id"],
                    items[j]["item_id"],
                    items[i]["domain"],
                    items[i]["gold"],
                    lengths[i],
                    lengths[j],
                ]
            )
    return matched


def interval(values, draws):
    return dict(**stats(values), ci95=np.quantile(draws, [0.025, 0.975]).tolist())


def evaluate(pred, gold, ids, control=False):
    rng = np.random.default_rng(20261204)
    n = len(pred)
    seed_draws = rng.integers(n, size=(10000, n))
    result = {"n": len(ids)}
    strata = []
    for label, opposite, suffix in [("negative", "positive", "neg"), ("positive", "negative", "pos")]:
        keep = [i for i in ids if gold[i] == label]
        result["n_" + suffix] = len(keep)
        result[suffix + "_gold_rate"] = len(keep) / len(ids)
        # Identical response vectors are exchangeable for the item bootstrap.
        # The multinomial draw retains all seed correlations for each sampled sentence.
        vectors, counts = np.unique(pred[:, keep].T, axis=0, return_counts=True)
        weights = rng.multinomial(len(keep), counts / len(keep), size=10000) / len(keep)
        metrics = {}
        for name, outcome in [
            ("opposite" if control else "cce", opposite),
            ("cr", label),
            ("neutral", "neutral"),
        ]:
            per_seed = (pred[:, keep] == outcome).mean(1)
            sampled = weights @ (vectors == outcome)
            draws = np.take_along_axis(sampled, seed_draws, axis=1).mean(1)
            metrics[name] = (per_seed, draws)
            result[name + "_" + suffix] = interval(per_seed, draws)
        values, draws = metrics["cr"]
        result["error_" + suffix] = interval(1 - values, 1 - draws)
        strata.append(metrics)
    for metric in strata[0]:
        values, draws = [(x + y) / 2 for x, y in zip(strata[0][metric], strata[1][metric])]
        result["macro_" + metric] = interval(values, draws)
    return result


def paired_conflict(left, right, gold, conflict):
    from probe_summary import summarize

    cells = {"macro_cce": [], "macro_cr": []}
    for label, opposite in [("negative", "positive"), ("positive", "negative")]:
        ids = [i for i in conflict if gold[i] == label]
        for metric, outcome in [("macro_cce", opposite), ("macro_cr", label)]:
            delta = (left[:, ids] == outcome).astype(float) - (right[:, ids] == outcome)
            cells[metric].append(delta / 2)
    return summarize(cells, paired=True)


def main():
    source = OUT / "e4_natural_semeval_items.csv"
    items = ref.load_csv(source if source.exists() else OUT / "e4_natural_semeval_items_textfree.csv")
    gold = np.array([r["gold"] for r in items])
    ids = [r["item_id"] for r in items]
    conflict = [i for i, r in enumerate(items) if r["subset"] == "natural_conflict"]
    controls = [i for i, r in enumerate(items) if r["subset"] == "conflict_free"]
    initial = [i for i in conflict if items[i]["initial"] == "1"]
    assert (len(set(ids)), len(conflict), len(controls), len(initial)) == (2470, 147, 2323, 39)
    subsets = {
        "natural_conflict": conflict,
        "initial_conflict": initial,
        "control_pool": controls,
        "matched_control": match(items, conflict, controls),
    }
    for domain in ("laptop", "restaurant"):
        subsets[domain + "_conflict"] = [i for i in conflict if items[i]["domain"] == domain]
        subsets[domain + "_control"] = [i for i in controls if items[i]["domain"] == domain]
    groups = {"vader": [None], **{a: SEEDS[:5] for a in ARCH}}
    groups.update({a + "_" + c: SEEDS for a in ("bert", "roberta") for c in CONDS})
    systems, missing, predictions_by_group = {}, {}, {}
    for name, seeds in groups.items():
        paths = [OUT / "e4_preds" / ("vader.csv" if s is None else f"{name}_seed{s}.csv") for s in seeds]
        absent = [p.name for p in paths if not p.exists()]
        if absent:
            missing[name] = absent
            continue
        predictions = []
        for p in paths:
            rows = ref.load_csv(p)
            assert [r["item_id"] for r in rows] == ids, p
            labels = [r["pred"] for r in rows]
            assert set(labels) <= set(ref.LABELS)
            predictions.append(labels)
        pred = np.array(predictions)
        predictions_by_group[name] = pred
        systems[name] = dict(
            seeds=[] if name == "vader" else seeds,
            subsets={k: evaluate(pred, gold, v, "control" in k) for k, v in subsets.items()},
        )
    paired = {}
    for arch in ("bert", "roberta"):
        left = arch + "_cca_sentiment"
        for condition in ("baseline", "ctrl_neutral"):
            right = arch + "_" + condition
            if left in systems and right in systems:
                paired[left + "_minus_" + condition] = paired_conflict(
                    predictions_by_group[left], predictions_by_group[right], gold, conflict
                )
    save(
        "e4_natural_conflict_results.json",
        dict(
            status="partial",
            api_status="deferred",
            local_status="partial" if missing else "complete",
            missing=missing,
            method=dict(
                draws=10000,
                seed=20261204,
                sd_ddof=1,
                paired="Exploratory differences on the same 147 sentences and ten seeds. Crossed bootstrap within gold strata. Two-sided Wilcoxon p values are unadjusted.",
                ci="Percentile 95%, sentences resampled within gold polarity, crossed with seeds when applicable. Gold composition is fixed.",
                labels="Uniform aspect polarity is a sentence-level proxy. Lexical opposition is not human-confirmed pragmatic conflict. VADER shares the screening lexicon.",
                controls="Report all controls and a sensitivity subset matched 1:1 without replacement by domain, gold polarity and nearest whitespace word count in source item order. Ties use item ID. Intervals condition on this match.",
                errors="Error includes neutral predictions. Opposite predictions are called CCE only on conflict items. Initial means a cue within the first five tokens.",
            ),
            selection=json.loads((OUT / "e4_natural_semeval_items.json").read_text()),
            systems=systems,
            exploratory_paired_natural_conflict=paired,
        ),
    )
    print("E4 complete groups", list(systems))


if __name__ == "__main__":
    main()
