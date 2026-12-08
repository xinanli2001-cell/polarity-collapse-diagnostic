"""Rebuild the revision's tables from retained predictions, VADER, LLM logprob caches, and annotation files."""
import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

POLARITIES = ("negative", "positive")
LABELS = ("negative", "positive", "neutral")
DIMS = ("overall_sentiment", "speaker_stance", "is_sarcastic", "is_natural")
ARCH_NAMES = {"bert": "BERT", "extended": "Aspect-BERT", "roberta": "RoBERTa"}
LLM_NAMES = {
    "gpt-4o": "GPT-4o", "gpt-4o-mini": "GPT-4o-mini",
    "gpt-4.1-2025-04-14": "GPT-4.1", "gpt-5.5-2026-04-23__effort-none": "GPT-5.5 (off)",
    "gpt-5.5-2026-04-23": "GPT-5.5 (default)", "o3-2025-04-16": "o3",
    "deepseek-v4-flash": "DeepSeek V4 Flash (default)",
    "deepseek-v4-flash__nothink": "DeepSeek V4 Flash (off)",
    "deepseek-v3": "Historical chat alias", "deepseek-r1": "Historical reasoner alias",
}
LLM_CACHE_FILES = {
    "GPT-4o": "gpt-4o-2024-11-20.json",
    "GPT-4o-mini": "gpt-4o-mini-2024-07-18.json",
    "GPT-4.1": "gpt-4.1-2025-04-14.json",
    "GPT-5.5 (off)": "gpt-5.5-2026-04-23__effort-none.json",
    "DeepSeek V4 Flash (off)": "deepseek-v4-flash__nothink.json",
    "DeepSeek V4 Flash (default)": "deepseek-v4-flash.json",
    "Historical chat alias": "deepseek-v3.json",
    "Historical reasoner alias": "deepseek-r1.json",
}


def key(row):
    return row["fact_id"], row["variant"]


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def prediction(rows, keys):
    result = {key(row): row["pred"] for row in rows}
    assert len(rows) == len(result) and result.keys() == keys
    assert set(result.values()) <= set(LABELS)
    return result


def bucket(token):
    t = (token or "").strip().lower()
    if t.startswith("pos"):
        return "positive"
    if t.startswith("neg"):
        return "negative"
    if t.startswith("neu"):
        return "neutral"
    return None


def parse_llm_proba(entry):
    bucket_lp = {}
    for item in entry.get("top", []):
        b = bucket(item["token"])
        if b is not None:
            bucket_lp[b] = max(bucket_lp.get(b, -1e9), item["logprob"])
    if bucket_lp:
        m = max(bucket_lp.values())
        exp = {k: math.exp(v - m) for k, v in bucket_lp.items()}
        z = sum(exp.values())
        return {lab: exp.get(lab, 0.0) / z for lab in LABELS}
    return {lab: (1.0 if lab == entry.get("raw_label") else 0.0) for lab in LABELS}


def compute_delta_pi(proba_runs, items, rng, count=10000):
    fact_ids = sorted({r["fact_id"] for r in items if r["variant"] == "none"}, key=int)
    cued_by_fact = {f: [r for r in items if r["fact_id"] == f and r["variant"] != "none"] for f in fact_ids}
    # Shape: (S, F, 6) where first 3 are pos cues or neg cues depending on row
    all_mat = np.zeros((len(proba_runs), len(fact_ids)), dtype=float)
    pos_vals, neg_vals = [], []
    for s_idx, pmap in enumerate(proba_runs):
        p_run, n_run = [], []
        for f_idx, f in enumerate(fact_ids):
            f_shifts = []
            for r in cued_by_fact[f]:
                cp = r["cue_polarity"]
                shift = pmap[f, r["variant"]][cp] - pmap[f, "none"][cp]
                f_shifts.append(shift)
                if cp == "positive":
                    p_run.append(shift)
                elif cp == "negative":
                    n_run.append(shift)
            all_mat[s_idx, f_idx] = float(np.mean(f_shifts))
        pos_vals.append(float(np.mean(p_run)))
        neg_vals.append(float(np.mean(n_run)))
    run_draws = rng.integers(len(proba_runs), size=(count, len(proba_runs)))
    n_f = len(fact_ids)
    fact_weights = rng.multinomial(n_f, np.full(n_f, 1.0 / n_f), size=count) / n_f
    boot_samples = np.einsum("bsf,bf->bs", all_mat[run_draws], fact_weights).mean(axis=1)
    run_means = all_mat.mean(axis=1)
    return {
        "overall": float(run_means.mean()),
        "positive_cue": float(np.mean(pos_vals)),
        "negative_cue": float(np.mean(neg_vals)),
        "sd": float(run_means.std(ddof=1)) if len(proba_runs) > 1 else None,
        "ci": np.quantile(boot_samples, (0.025, 0.975)).tolist(),
    }


def means(array, weights):
    return np.einsum("bsf,bf->bs", array, weights).mean(axis=1)


def draws(rng, runs, widths, count=10000):
    return (
        rng.integers(runs, size=(count, runs)),
        [rng.multinomial(n, np.full(n, 1 / n), size=count) / n for n in widths],
    )


def intervals(cells, resample):
    runs, weights = resample
    samples = sum(means(cell[runs], weight) for cell, weight in zip(cells, weights)) / 2
    return np.quantile(samples, (0.025, 0.975)).tolist()


def evaluate(predictions, items):
    facts = {row["fact_id"]: row["context_polarity"] for row in items if row["variant"] == "none"}
    conflicts = {
        f: [row for row in items if row["fact_id"] == f and row["cue_polarity"] in POLARITIES
            and row["cue_polarity"] != y]
        for f, y in facts.items() if y in POLARITIES
    }
    groups = [[f for f in conflicts if facts[f] == polarity] for polarity in POLARITIES]
    keys = sorted(conflicts)
    flips = []
    for pred in predictions:
        flips.append(np.mean([pred[key(row)] != pred[row["fact_id"], "none"]
                              for row in items if row["variant"] != "none"]))
    metrics = {}
    transitions = []
    for pred in predictions:
        counts = {}
        for f in keys:
            y = facts[f]
            cue = "positive" if y == "negative" else "negative"
            correct = pred[f, "none"] == y
            out = [pred[key(row)] for row in conflicts[f]]
            counts[f] = (out.count(cue), out.count(y), out.count("neutral"), int(correct))
        transitions.append(counts)
    arrays = [
        np.asarray([[row[f] for f in group] for row in transitions], dtype=float)
        for group in groups
    ]
    for i, name in enumerate(("cce", "cr", "neutral", "bfa")):
        divisor = 1 if name == "bfa" else 3
        cells = [a[:, :, i] / divisor for a in arrays]
        strata = [a.mean(axis=1) for a in cells]
        macro = (strata[0] + strata[1]) / 2
        pooled = np.average(strata, axis=0, weights=[len(g) for g in groups])
        metrics[name] = {
            "negative": float(strata[0].mean()),
            "positive": float(strata[1].mean()),
            " negative_sd": float(strata[0].std(ddof=1)) if len(predictions) > 1 else None,
            "positive_sd": float(strata[1].std(ddof=1)) if len(predictions) > 1 else None,
            "macro": float(macro.mean()),
            "pooled": float(pooled.mean()),
            "pooled_sd": float(pooled.std(ddof=1)) if len(predictions) > 1 else None,
            "sd": float(macro.std(ddof=1)) if len(predictions) > 1 else None,
        }
        del metrics[name][" negative_sd"]
        metrics[name]["negative_sd"] = float(strata[0].std(ddof=1)) if len(predictions) > 1 else None
    neg_rates = []
    for pred in predictions:
        neg_cnt = sum(pred[key(row)] == "negative" for f in keys for row in conflicts[f])
        neg_rates.append(neg_cnt / 156.0)
    metrics["conflict_neg_rate"] = {
        "mean": float(np.mean(neg_rates)),
        "sd": float(np.std(neg_rates, ddof=1)) if len(predictions) > 1 else None,
    }
    metrics["flip"] = float(np.mean(flips))
    metrics["flip_sd"] = float(np.std(flips, ddof=1)) if len(predictions) > 1 else None
    return metrics, arrays


def xlsx(path):
    rows = iter(load_workbook(path, read_only=True, data_only=True).active.values)
    header = next(rows)
    return {row[0]: dict(zip(header, row)) for row in rows if row[0]}


def annotation(repo):
    folder = repo / "annotation"
    pair = [{k: v for p in sorted(folder.glob(f"validation_annotator{r}_batch*.xlsx"))
             for k, v in xlsx(p).items()} for r in ("A", "B")]
    keys = {row["id"]: row for row in load_csv(folder / "_validation_key_PRIVATE.csv")}
    arbitration = xlsx(folder / "validation_arbitrator.xlsx")
    assert len(keys) == 260 and all(r.keys() == keys.keys() for r in pair)
    groups = {"All": list(keys)}
    for polarity in POLARITIES:
        groups[polarity] = [i for i, row in keys.items() if row["context_polarity"] == polarity
                            and set((row["cue_polarity"], polarity)) == set(POLARITIES)]
    no_cue_ids = [i for i, row in keys.items() if row["cue_polarity"] == "none"]
    same_cue_ids = [i for i, row in keys.items() if row["cue_polarity"] == row["context_polarity"]]
    assert len(no_cue_ids) == 52 and len(same_cue_ids) == 52
    rows = []
    for group, ids in groups.items():
        for dim in DIMS:
            a, b = [[r[i][dim] for i in ids] for r in pair]
            levels = LABELS if dim in DIMS[:2] else ("yes", "no")
            assert set(a + b) <= set(levels)
            n = len(ids)
            agreement = sum(x == y for x, y in zip(a, b))
            expected = sum(a.count(v) * b.count(v) for v in levels) / n**2
            kappa = (agreement / n - expected) / (1 - expected) if expected < 1 else None
            rows.append((group, dim, n, agreement, kappa))
    conflict = groups["negative"] + groups["positive"]
    raw_aligned = sum(r[i]["speaker_stance"] == keys[i]["context_polarity"] for r in pair for i in conflict)
    agreed_aligned = sum(all(r[i]["speaker_stance"] == keys[i]["context_polarity"] for r in pair) for i in conflict)
    raw_sarc_conflict = sum(r[i]["is_sarcastic"] == "yes" for r in pair for i in conflict)
    raw_sarc_nocue = sum(r[i]["is_sarcastic"] == "yes" for r in pair for i in no_cue_ids)
    raw_sarc_same = sum(r[i]["is_sarcastic"] == "yes" for r in pair for i in same_cue_ids)
    adj_sarc_nocue = sum(
        (pair[0][i]["is_sarcastic"] if pair[0][i]["is_sarcastic"] == pair[1][i]["is_sarcastic"]
         else arbitration[i]["is_sarcastic"]) == "yes"
        for i in no_cue_ids
    )
    adj_sarc_same = sum(
        (pair[0][i]["is_sarcastic"] if pair[0][i]["is_sarcastic"] == pair[1][i]["is_sarcastic"]
         else arbitration[i]["is_sarcastic"]) == "yes"
        for i in same_cue_ids
    )
    output = {
        "agreement": rows,
        "raw_aligned": raw_aligned,
        "agreed_aligned": agreed_aligned,
        "sarcasm_controls": {
            "raw_conflict_yes_of_312": raw_sarc_conflict,
            "raw_nocue_yes_of_104": raw_sarc_nocue,
            "raw_samecue_yes_of_104": raw_sarc_same,
            "adjudicated_nocue_yes_of_52": adj_sarc_nocue,
            "adjudicated_samecue_yes_of_52": adj_sarc_same,
        },
    }
    for polarity in POLARITIES:
        ids = groups[polarity]
        final = {
            dim: [pair[0][i][dim] if pair[0][i][dim] == pair[1][i][dim] else arbitration[i][dim]
                  for i in ids] for dim in DIMS
        }
        output[polarity] = {
            "assessment": sum(v == polarity for v in final["speaker_stance"]),
            "natural": final["is_natural"].count("yes"),
            "sarcastic": final["is_sarcastic"].count("yes"),
        }
    return output


def run_vader(repo, items):
    sys.path.insert(0, str(repo))
    from intervention.models import BaselineModel
    from src.models.baseline import RuleBasedABSA
    rule_absa = RuleBasedABSA()
    base_prob = BaselineModel()
    preds, probas = {}, {}
    for row in items:
        k = key(row)
        preds[k] = rule_absa.predict(row["text"], "overall")
        _, pr = base_prob.predict(row["text"], "overall")
        probas[k] = pr
    return preds, probas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("cuda_zip", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    items = load_csv(args.repo / "data/intervention.csv")
    keys = {key(row) for row in items}
    rng = np.random.default_rng(20261202)
    runs = {}
    for p in sorted((args.repo / "outputs/intervention/preds").glob("*.csv")):
        if p.stem.startswith("llm_"):
            name = LLM_NAMES[p.stem[4:].split("_rep")[0]]
        else:
            name = ARCH_NAMES[p.stem.split("_seed")[0]]
        runs.setdefault(name, []).append((p.stem, prediction(load_csv(p), keys)))
    assert len(runs) == 13 and sum(map(len, runs.values())) == 29

    vader_preds, vader_probas = run_vader(args.repo, items)
    runs["VADER"] = [("vader_deterministic", vader_preds)]
    actual_runs = runs.copy()
    for label in LABELS:
        runs[f"Always {label}"] = [(label, dict.fromkeys(keys, label))]

    main_results = {}
    transitions = []
    for name, records in runs.items():
        metrics, cells = evaluate([r[1] for r in records], items)
        assert [a.shape[1] for a in cells] == [36, 16]
        assert all(np.all(a[:, :, :3].sum(axis=2) == 3) for a in cells)
        resample = draws(rng, len(records), [36, 16])
        for i, metric in enumerate(("cce", "cr", "neutral", "bfa")):
            divisor = 1 if metric == "bfa" else 3
            metrics[metric]["ci"] = intervals([a[..., i] / divisor for a in cells], resample)
        pos = cells[1][..., 0].mean(axis=0) / 3
        loo = (metrics["cce"]["negative"] + (pos.sum() - pos) / 15) / 2
        metrics["leave_positive_out"] = [float(loo.min()), float(loo.max())]
        metrics["runs"] = len(records)
        main_results[name] = metrics
        for run, (run_id, _) in enumerate(records):
            for polarity, cell in zip(POLARITIES, cells):
                eligible = cell[run, :, 3].astype(bool)
                cce, cr, neutral = cell[run, eligible, :3].sum(axis=0).astype(int)
                transitions.append((name, run_id, polarity, int(eligible.sum()), int(3 * eligible.sum()),
                                    int(cce), int(neutral), int(cr)))

    # Confidence shift Delta_pi from VADER and cached LLM token logprobs
    delta_rng = np.random.default_rng(20261204)
    main_results["VADER"]["delta_pi"] = compute_delta_pi([vader_probas], items, delta_rng)
    for sys_name, cache_fname in LLM_CACHE_FILES.items():
        cache_path = args.repo / "outputs/llm_cache" / cache_fname
        cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        proba_map = {key(r): parse_llm_proba(cache_data[r["text"]]) for r in items}
        dp = compute_delta_pi([proba_map], items, delta_rng)
        dp["cached_top_logprobs_lengths"] = sorted({len(v.get("top", [])) for v in cache_data.values()})
        main_results[sys_name]["delta_pi"] = dp

    # Regression checks
    assert abs(main_results["GPT-4o"]["cr"]["positive"] - 3 / 48) < 1e-12
    assert abs(main_results["VADER"]["cce"]["macro"] - 0.96875) < 1e-12
    assert abs(main_results["VADER"]["bfa"]["macro"] - 0.2847222222222222) < 1e-12
    assert main_results["Always positive"]["cce"]["macro"] == 0.5
    assert main_results["Always neutral"]["cce"]["macro"] == 0
    assert ("Aspect-BERT", "extended_seed2024", "negative", 0, 0, 0, 0, 0) in transitions

    cuda = {}
    with ZipFile(args.cuda_zip) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if "/mitigation_preds_staging/" in name and name.endswith(".csv"):
                arch, condition, seed = Path(name).stem.split("_")
                csv_rows = csv.DictReader(io.StringIO(archive.read(name).decode()))
                cuda.setdefault((arch, condition), {})[seed] = prediction(list(csv_rows), keys)
    replication = {}
    for arch in ("bert", "roberta"):
        seed_ids = sorted(cuda[arch, "baseline"])
        assert len(seed_ids) == 10 and seed_ids == sorted(cuda[arch, "augmented"])
        b, b_arrays = evaluate([cuda[arch, "baseline"][i] for i in seed_ids], items)
        a, a_arrays = evaluate([cuda[arch, "augmented"][i] for i in seed_ids], items)
        resample = draws(rng, len(seed_ids), [36, 16])
        effects = {}
        for i, metric in enumerate(("cce", "cr", "neutral", "bfa")):
            divisor = 1 if metric == "bfa" else 3
            effect_cells = [(new[..., i] - old[..., i]) / divisor for old, new in zip(b_arrays, a_arrays)]
            effects[metric] = [a[metric]["macro"] - b[metric]["macro"], *intervals(effect_cells, resample)]
        empty = []
        for condition, group in (("baseline", b_arrays), ("augmented", a_arrays)):
            for index, seed in enumerate(seed_ids):
                for polarity, array in zip(POLARITIES, group):
                    count = array[index, :, 3].astype(bool)
                    cce, cr, neutral = array[index, count, :3].sum(axis=0).astype(int)
                    transitions.append((ARCH_NAMES[arch] + " (CUDA)", condition + "_" + seed, polarity,
                                        int(count.sum()), int(3 * count.sum()), int(cce), int(neutral), int(cr)))
                    if not count.any():
                        empty.append([condition, seed, polarity])
        replication[ARCH_NAMES[arch]] = {"baseline": b, "augmented": a, "change": effects, "empty": empty}
    assert replication["BERT"]["empty"] == [["baseline", "seed2", "negative"], ["baseline", "seed5", "negative"],
                                            ["augmented", "seed42", "negative"]]
    with (args.out / "eligible_transitions.csv").open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(("system", "run", "fact_polarity", "eligible_facts", "eligible_variants", "cue", "neutral", "correct"))
        writer.writerows(transitions)
    result = {"main": main_results, "cuda": replication, "annotation": annotation(args.repo)}
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{sum(map(len, actual_runs.values()))} retained+VADER runs, 40 CUDA runs, {len(transitions)} polarity rows")


if __name__ == "__main__":
    main()
