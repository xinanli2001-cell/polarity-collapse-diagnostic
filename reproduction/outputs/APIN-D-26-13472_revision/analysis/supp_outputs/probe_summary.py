"""Rebuild E1–E3 from complete prediction groups. No network or training."""

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t, wilcoxon
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import reanalyze as ref
from mps_effects import holm

DATA = OUT.parents[3] / "sarcasm-cue-reliance/data"
PROBES = OUT.parent / "supp_probes"
CONFIG = json.loads((PROBES / "control_augmentation_config.json").read_text())
SEEDS = CONFIG["seeds_10"]
ARCH = ["bert", "extended", "roberta"]
CONDS = ["baseline", "cca_sentiment", "ctrl_neutral"]
PAIRS = [("cca_sentiment", "baseline"), ("ctrl_neutral", "baseline"), ("cca_sentiment", "ctrl_neutral")]
METHOD = dict(
    draws=10000,
    seed=20261204,
    sd_ddof=1,
    ci="95% percentile, crossed seed and fact; polarity-stratified for conflict endpoints. Same draws within each pair.",
    polarity="neg and pos denote fact polarity except in delta_pi, where they denote cue polarity.",
    wilcoxon="Two-sided signed-rank on paired seed differences, zeros dropped, raw p. All-zero differences assigned p=1. Exploratory multiple endpoints.",
    delta_pi="Mean change in probability assigned to the cue polarity versus the corresponding no-cue text. VADER uses component scores.",
)
API = dict(
    status="deferred", reason="No paid API calls. No complete verified cache for these new probes."
)


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@lru_cache(maxsize=12)
def weights(n, widths):
    # Use the same draws as reanalyze.py. Seed multiplicities avoid large replicated tensors.
    idx, facts = ref.draws(np.random.default_rng(20261204), n, widths)
    seeds = np.stack([(idx == i).mean(1) for i in range(n)], axis=1)
    return seeds, facts


def stats(values):
    return dict(
        mean=float(values.mean()),
        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
        per_seed=values.tolist(),
    )


def summarize(cells, paired=False):
    result = {}
    for name, parts in cells.items():
        # Each part is seed x fact, already weighted for macro or pooled aggregation.
        values = sum(x.mean(1) for x in parts)
        sw, fw = weights(len(values), tuple(x.shape[1] for x in parts))
        samples = sum(((w @ x.T) * sw).sum(1) for x, w in zip(parts, fw))
        result[name] = stats(values)
        result[name]["ci95"] = np.quantile(samples, [0.025, 0.975]).tolist()
        if paired:
            result[name]["wilcoxon_p"] = signed_rank(values)
    return result


def signed_rank(diff):
    d = np.round(diff, 13)  # avoid splitting mathematical ties through floating-point noise
    return float(wilcoxon(d, alternative="two-sided").pvalue) if np.any(d) else 1.0


def read_group(items, paths):
    keys = {ref.key(r) for r in items}
    assert len(keys) == len(items) == 553
    predictions, shifts, flips = [], [], []
    facts = sorted({r["fact_id"] for r in items}, key=int)
    cues = {(f, p): [] for f in facts for p in ref.POLARITIES}
    for r in items:
        if r["variant"] != "none":
            cues[r["fact_id"], r["cue_polarity"]].append(ref.key(r))
    assert all(len(v) == 3 for v in cues.values())
    for path in paths:
        rows = ref.load_csv(path)
        pred = ref.prediction(rows, keys)
        probs = {ref.key(r): {p: float(r["p_" + p]) for p in ref.LABELS} for r in rows}
        a = np.array([list(v.values()) for v in probs.values()])
        tol = 0.0011 if path.stem == "vader" else 1e-5
        if not (np.all((a >= 0) & (a <= 1)) and np.allclose(a.sum(1), 1, atol=tol)):
            raise ValueError(f"Invalid probability vector in {path}")
        if path.stem != "vader" and any(max(v, key=v.get) != pred[k] for k, v in probs.items()):
            raise ValueError(f"Label mismatch in {path}")
        predictions.append(pred)
        shifts.append(
            [
                [np.mean([probs[k][p] - probs[f, "none"][p] for k in cues[f, p]]) for f in facts]
                for p in ref.POLARITIES
            ]
        )
        flips.append(
            [
                np.mean([pred[k] != pred[f, "none"] for p in ref.POLARITIES for k in cues[f, p]])
                for f in facts
            ]
        )
    original, arrays = ref.evaluate(predictions, items)
    assert [x.shape[1] for x in arrays] == [36, 16]
    shifts = np.array(shifts)
    cells = dict(
        delta_pi=[shifts.mean(1)],
        delta_pi_neg=[shifts[:, 0]],
        delta_pi_pos=[shifts[:, 1]],
        flip=[np.array(flips)],
    )
    for i, metric in enumerate(["cce", "cr", "neutral", "bfa"]):
        neg, pos = [x[:, :, i] / (1 if metric == "bfa" else 3) for x in arrays]
        cells["macro_" + metric] = [neg / 2, pos / 2]
        assert np.isclose((neg.mean() + pos.mean()) / 2, original[metric]["macro"])
        if metric in ("cce", "cr"):
            cells["pooled_" + metric] = [neg * 36 / 52, pos * 16 / 52]
            cells["neg_" + metric] = [neg]
            cells["pos_" + metric] = [pos]
    eligible = []
    for i, path in enumerate(paths):
        counts = {}
        for polarity, x in zip(ref.POLARITIES, arrays):
            selected = x[i, x[i, :, 3] == 1]
            n = len(selected)
            counts[polarity] = dict(
                facts=n,
                variants=3 * n,
                cue=int(selected[:, 0].sum()),
                retained=int(selected[:, 1].sum()),
                neutral=int(selected[:, 2].sum()),
            )
        rates = [c["cue"] / c["variants"] for c in counts.values() if c["variants"]]
        conditional = sum(rates) / 2 if len(rates) == 2 else None
        eligible.append(dict(run=path.stem, by_fact_polarity=counts, conditional_macro_cce=conditional))
    return cells, eligible


def test_scores(paths):
    gold = [r["sentiment"] for r in ref.load_csv(DATA / "final/test.csv")]
    assert len(gold) == 123
    scores = []
    for path in paths:
        rows = ref.load_csv(path.parent / "test" / path.name)
        assert [int(r["row_id"]) for r in rows] == list(range(len(gold)))
        pred = [r["pred"] for r in rows]
        assert set(pred) <= set(ref.LABELS)
        scores.append(f1_score(gold, pred, average="macro", zero_division=0))
    return np.array(scores)


def test_effect(diff):
    result = stats(diff)
    se = result["sd"] / np.sqrt(len(diff))
    df = len(diff) - 1
    radius = t.ppf(0.95, df) * se
    m = result["mean"]
    result.update(ci90_paired_t=[m - radius, m + radius], wilcoxon_p=signed_rank(diff), tost_margin=0.05)
    result["tost_p"] = float(max(t.sf((m + 0.05) / se, df), t.cdf((m - 0.05) / se, df))) if se else None
    return result


def collect(items, folder, groups, mitigation=False):
    systems, paired, missing = {}, {}, {}
    raw, tests = {}, {}
    for name, seeds in groups.items():
        paths = [folder / (f"{name}_seed{s}.csv" if s is not None else "vader.csv") for s in seeds]
        absent = [
            p.name
            for p in paths
            if not p.exists() or (mitigation and not (folder / "test" / p.name).exists())
        ]
        if absent:
            missing[name] = absent
            continue
        cells, eligible = read_group(items, paths)
        raw[name] = cells
        row = dict(seeds=seeds if name != "vader" else [], metrics=summarize(cells), eligible=eligible)
        if mitigation:
            tests[name] = test_scores(paths)
            row["test_macro_f1"] = stats(tests[name])
        systems[name] = row
    for arch in ("bert", "roberta"):
        for left, right in PAIRS:
            a, b = arch + "_" + left, arch + "_" + right
            if a not in raw or b not in raw:
                continue
            diff = {k: [x - y for x, y in zip(raw[a][k], raw[b][k])] for k in raw[a]}
            effects = summarize(diff, paired=True)
            if mitigation:
                effects["test_macro_f1"] = test_effect(tests[a] - tests[b])
            paired[a + "_minus_" + right] = effects
    return dict(
        status="partial" if missing else "complete", systems=systems, paired=paired, missing=missing
    )


def historical_agreement(systems):
    old = DATA.parent / "outputs/intervention/preds"
    for arch, system in systems.items():
        checks = {}
        for seed in system["seeds"]:
            name = f"{arch}_seed{seed}.csv"
            new = {ref.key(r): r["pred"] for r in ref.load_csv(OUT / "preds_proba" / name)}
            previous = ref.prediction(ref.load_csv(old / name), new.keys())
            checks[seed] = sum(new[k] != previous[k] for k in new)
        system["changed_labels_vs_archived_out_of_553"] = checks


def accuracy_holm(paired):
    # Keep the manuscript's original four tests separate from the new control contrasts.
    family = {}
    for arch in ("bert", "roberta"):
        key = arch + "_cca_sentiment_minus_baseline"
        if key not in paired:
            return None
        for test in ("wilcoxon_p", "tost_p"):
            value = paired[key]["test_macro_f1"][test]
            if value is None:
                return None
            family[arch + "_" + test] = value
    return holm(family)


def main():
    main_items = ref.load_csv(DATA / "intervention.csv")
    primary = {a: SEEDS[:5] for a in ARCH}
    mitigation = {a + "_" + c: SEEDS for a in ("bert", "roberta") for c in CONDS}
    e1 = collect(main_items, OUT / "preds_proba", primary)
    historical_agreement(e1["systems"])
    save(
        "e1_finetuned_delta_pi.json",
        dict(method=METHOD, n_facts=79, n_cued=474, n_per_cue_polarity=237, **e1),
    )
    e3 = collect(main_items, OUT / "e3_mitigation_preds", mitigation, True)
    import torch

    save(
        "e3_control_mitigation.json",
        dict(
            method=METHOD,
            design=CONFIG,
            original_accuracy_family_holm_p=accuracy_holm(e3["paired"]),
            backend="mps",
            torch=torch.__version__,
            test="123 fixed aspect rows (115 unique IDs), verified from test.csv despite the specification stating 124, unrounded macro-F1. Paired t interval and TOST over seeds only.",
            **e3,
        ),
    )
    probes = {}
    for path in sorted(PROBES.glob("intervention_*.csv")):
        name = path.stem.removeprefix("intervention_")
        probes[name] = collect(
            ref.load_csv(path), OUT / "e2_preds" / name, {"vader": [None], **primary, **mitigation}
        )
    assert len(probes) == 5
    local = "complete" if all(p["status"] == "complete" for p in probes.values()) else "partial"
    save(
        "e2_generalization_summary.json",
        dict(status="partial", local_status=local, api=API, method=METHOD, probes=probes),
    )
    print("Complete groups: E1", list(e1["systems"]), "E3", list(e3["systems"]), "E2 local", local)


if __name__ == "__main__":
    main()
