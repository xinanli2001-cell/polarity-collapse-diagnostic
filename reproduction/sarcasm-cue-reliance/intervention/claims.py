"""Round-16 claim registry: the single place where every statistical claim the
manuscript makes is declared.

Why this exists
---------------
Rounds 1-13 verified table cells only. Round 15 added a prose p-value sweep but
keyed coverage on the *numeric string*, so a legitimate 0.625 elsewhere in the
paper signed off for a wrong 0.625 in the abstract; the audit reproduced that
false pass, and so did we. A value is not an identity. This registry therefore
keys everything on ``(claim_id, file, occurrence)``:

  * every claim declares EVERY place it is restated -- English body, abstract,
    Chinese manuscript, cover letter, table cell -- each with its own regex;
  * a registered occurrence that no longer matches is a FAILURE (the claim has
    silently stopped being verified), not a skip;
  * a statistical expression found by the scanner that maps to no registered
    occurrence is a FAILURE (something new is unverified);
  * exemptions attach to one claim_id with a stated reason, never to a number.

Verification vs diagnosis (task book s4): a claim passes only when the test the
manuscript SAYS it ran reproduces the quoted value. Other candidate tests are
computed solely to diagnose a mislabelling; matching some other test is never a
pass.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
from statistics import mean

import os

# REPO is where the frozen INPUTS live. It is overridable so the mutation
# battery can point the verifier at a corrupted copy of the data without
# touching the real outputs/ tree, and so a package can run against its own
# bundled source_evidence/ instead of a machine-specific repo path.
REPO = Path(os.environ.get("R16_REPO_OVERRIDE") or Path(__file__).resolve().parents[1])
PREDS = REPO / "outputs/intervention/preds"
FT_SEEDS = [42, 1, 7, 2024, 123]


def configure_repo(path: str | Path) -> None:
    """Set the single data root used by every recomputation path.

    This is called from the verifier after CLI parsing.  Previously ``--root``
    selected only the text files while statistics still came from the checkout
    captured at import time, so a mutated data root could appear to pass.
    """
    global REPO, PREDS
    REPO = Path(path).resolve()
    PREDS = REPO / "outputs/intervention/preds"
    os.environ["R16_REPO_OVERRIDE"] = str(REPO)

# ---------------------------------------------------------------------------
# input contract (task book s5)
# ---------------------------------------------------------------------------
VALID_LABELS = {"positive", "negative", "neutral"}


class InputContractError(Exception):
    """Raised when an input file violates its declared contract. Never caught
    and downgraded into a smaller denominator -- a missing seed or a bad label
    must fail the run, not quietly shrink the sample."""


def load_preds_strict(path: Path, expect_keys: set | None = None) -> dict:
    if not path.exists():
        raise InputContractError(f"missing prediction file: {path}")
    d: dict = {}
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8")), start=2):
        if "fact_id" not in r or "variant" not in r or "pred" not in r:
            raise InputContractError(f"{path}:{i} missing required column")
        k = (r["fact_id"], r["variant"])
        if k in d:
            raise InputContractError(f"{path}:{i} duplicate item id {k}")
        if r["pred"] not in VALID_LABELS:
            raise InputContractError(f"{path}:{i} illegal label {r['pred']!r}")
        d[k] = r["pred"]
    if expect_keys is not None and set(d) != expect_keys:
        miss, extra = expect_keys - set(d), set(d) - expect_keys
        raise InputContractError(
            f"{path}: item-id set mismatch ({len(miss)} missing, {len(extra)} extra)")
    return d


def load_per_seed_strict(json_path: Path, key: str, seeds: list) -> tuple[list, list]:
    """Seed-paired baseline/augmented values. Pairs are aligned by POSITION in
    the stored record, which lists seeds in a declared order; the seed list is
    verified against that order, and any length mismatch fails rather than
    being truncated to the shorter list."""
    if not json_path.exists():
        raise InputContractError(f"missing record: {json_path}")
    rec = json.load(open(json_path))
    if rec.get("seeds") != seeds:
        raise InputContractError(
            f"{json_path}: seed list {rec.get('seeds')} != expected {seeds}")
    try:
        b = [x[key] for x in rec["per_seed"]["baseline"]]
        a = [x[key] for x in rec["per_seed"]["augmented"]]
    except (KeyError, TypeError) as exc:
        raise InputContractError(f"{json_path}: missing per-seed field {key!r}") from exc
    if len(b) != len(seeds) or len(a) != len(seeds):
        raise InputContractError(
            f"{json_path}: {key} has {len(b)}/{len(a)} values for {len(seeds)} seeds")
    for v in b + a:
        if (not isinstance(v, (int, float)) or not math.isfinite(v)
                or not 0 <= float(v) <= 1):
            raise InputContractError(
                f"{json_path}: {key} contains a non-finite or out-of-range value {v!r}")
    return b, a


# ---------------------------------------------------------------------------
# recompute functions -- each returns {"stated": value, "candidates": {...}}
# ---------------------------------------------------------------------------

def _load_stratified():
    """Import stratified_cce from wherever this module lives -- next to it in a
    delivered package, or under intervention/ in the repo. The round-15 package
    shipped without this module and therefore could not run at all outside the
    author's checkout."""
    import sys
    for cand in (Path(__file__).resolve().parent, REPO / "intervention"):
        if (cand / "stratified_cce.py").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    from stratified_cce import load_items, scores
    return load_items, scores


def expected_item_keys():
    """The exact (fact_id, variant) set every prediction file must contain.
    Derived from the frozen item file, so a prediction file with dropped, extra
    or renamed rows fails instead of silently shrinking the denominator."""
    load_items, _ = _load_stratified()
    rows, _ctx, _conf = load_items()
    return {(r["fact_id"], r["variant"]) for r in rows}


def _scores_for(arch: str, seed: int, metric: str):
    load_items, scores = _load_stratified()
    rows, ctx, conflicting = load_items()
    pr = load_preds_strict(PREDS / f"{arch}_seed{seed}.csv",
                           expect_keys={(r["fact_id"], r["variant"]) for r in rows})
    value = scores(conflicting, ctx,
                   lambda r: pr.get((r["fact_id"], r["variant"])))[metric]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputContractError(
            f"{arch} seed {seed}: {metric} is undefined (a required polarity stratum may be empty)")
    return value


def _candidates_one_sample(vals, mu):
    from scipy.stats import wilcoxon, ttest_1samp
    d = [v - mu for v in vals]
    out = {}
    for name, alt in (("wilcoxon_two_sided", "two-sided"),
                      ("wilcoxon_one_sided_greater", "greater"),
                      ("wilcoxon_one_sided_less", "less")):
        out[name] = float(wilcoxon(d, alternative=alt).pvalue)
    out["ttest_one_sample"] = float(ttest_1samp(vals, mu).pvalue)
    return out


def _candidates_paired(a, b):
    from scipy.stats import wilcoxon, ttest_rel
    out = {}
    for name, alt in (("wilcoxon_two_sided", "two-sided"),
                      ("wilcoxon_one_sided_greater", "greater"),
                      ("wilcoxon_one_sided_less", "less")):
        out[name] = float(wilcoxon(a, b, alternative=alt).pvalue)
    out["ttest_paired"] = float(ttest_rel(a, b).pvalue)
    return out


def rc_macro_cce_vs_baseline(arch: str):
    vals = [_scores_for(arch, s, "macro_cce") for s in FT_SEEDS]
    return {"candidates": _candidates_one_sample(vals, 0.5), "n": len(vals)}


def rc_pooled_cr_vs_gpt4o_all():
    """The manuscript sentence covers every fine-tuned architecture, so verify
    every architecture and report the WORST case. Checking one architecture
    would leave the sentence's actual scope unverified."""
    per = {a: rc_pooled_cr_vs_gpt4o(a) for a in ("bert", "extended", "roberta")}
    key = "wilcoxon_one_sided_less"
    worst = max(per, key=lambda a: per[a]["candidates"][key])
    out = dict(per[worst])
    out["per_architecture"] = {a: per[a]["candidates"][key] for a in per}
    out["worst_architecture"] = worst
    return out


def rc_pooled_cr_vs_gpt4o(arch: str):
    load_items, scores = _load_stratified()
    rows, ctx, conflicting = load_items()
    g = load_preds_strict(PREDS / "llm_gpt-4o.csv",
                          expect_keys={(r["fact_id"], r["variant"]) for r in rows})
    ref = scores(conflicting, ctx, lambda r: g.get((r["fact_id"], r["variant"])))["pooled_cr"]
    vals = [_scores_for(arch, s, "pooled_cr") for s in FT_SEEDS]
    return {"candidates": _candidates_one_sample(vals, ref), "n": len(vals),
            "reference": ref}


def rc_flip_rate_pair():
    rec = json.load(open(REPO / "outputs/intervention/multiseed_metrics.json"))
    if rec.get("seeds") != FT_SEEDS:
        raise InputContractError(
            f"multiseed_metrics.json seeds {rec.get('seeds')} != expected {FT_SEEDS}")
    per = rec["per_seed"]["expanded"]
    a = [x["flip_rate"] for x in per["bert"]]
    b = [x["flip_rate"] for x in per["extended"]]
    if len(a) != len(b) or len(a) != len(FT_SEEDS):
        raise InputContractError(
            f"flip-rate seed counts are {len(a)}/{len(b)}, expected {len(FT_SEEDS)}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
               for v in a + b):
        raise InputContractError("flip-rate record contains a non-finite or out-of-range value")
    return {"candidates": _candidates_paired(a, b), "n": len(a)}


def rc_flip_rate_roberta_vs_bert():
    rec = json.load(open(REPO / "outputs/intervention/multiseed_metrics.json"))
    if rec.get("seeds") != FT_SEEDS:
        raise InputContractError(
            f"multiseed_metrics.json seeds {rec.get('seeds')} != expected {FT_SEEDS}")
    per = rec["per_seed"]["expanded"]
    a = [x["flip_rate"] for x in per["roberta"]]
    b = [x["flip_rate"] for x in per["bert"]]
    if len(a) != len(b) or len(a) != len(FT_SEEDS):
        raise InputContractError(
            f"flip-rate seed counts are {len(a)}/{len(b)}, expected {len(FT_SEEDS)}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
               for v in a + b):
        raise InputContractError("flip-rate record contains a non-finite or out-of-range value")
    return {"candidates": _candidates_paired(a, b), "n": len(a)}


MITIG_SEEDS = [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]


def rc_mitigation(arch: str, key: str):
    b, a = load_per_seed_strict(
        REPO / f"outputs/intervention/mitigation_stratified_{arch}.json", key, MITIG_SEEDS)
    return {"candidates": _candidates_paired(b, a), "n": len(b),
            "base_mean": mean(b), "aug_mean": mean(a)}


def rc_tost(arch: str):
    from scipy.stats import t as tdist
    b, a = load_per_seed_strict(
        REPO / f"outputs/intervention/mitigation_stratified_{arch}.json",
        "test_macro_f1", MITIG_SEEDS)
    d = [x - y for x, y in zip(b, a)]
    n = len(d); m = mean(d)
    sd = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5
    se = sd / n ** 0.5
    p = max(1 - tdist.cdf((m + 0.05) / se, n - 1), tdist.cdf((m - 0.05) / se, n - 1))
    crit = tdist.ppf(0.95, n - 1)
    return {"candidates": {"tost": float(p)}, "n": n, "mean_diff": m,
            "ci90": (m - crit * se, m + crit * se)}


def _holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjustment, returned in the input order."""
    if not pvals or not all(math.isfinite(p) and 0 <= p <= 1 for p in pvals):
        raise InputContractError("Holm family contains an invalid p value")
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    adjusted = [0.0] * len(pvals)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[idx]))
        adjusted[idx] = running
    return adjusted


def rc_mitigation_holm(arch: str, key: str):
    """The final six-test cue-reliance family, jointly across architectures."""
    members = [(a, k) for a in ("bert", "roberta")
               for k in ("macro_cce", "cond_macro_cce", "macro_cr")]
    raw = [rc_mitigation(a, k)["candidates"]["wilcoxon_two_sided"]
           for a, k in members]
    adjusted = _holm(raw)
    idx = members.index((arch, key))
    return {"candidates": {"holm_adjusted": adjusted[idx]},
            "n": len(members), "raw_p": raw[idx],
            "family_members": [f"{a}.{k}" for a, k in members]}


def rc_accuracy_holm(arch: str, analysis: str):
    """The final four-test accuracy family: two differences plus two TOSTs."""
    members: list[tuple[str, str]] = []
    raw: list[float] = []
    for a in ("bert", "roberta"):
        members.extend([(a, "difference"), (a, "tost")])
        raw.append(rc_mitigation(a, "test_macro_f1")["candidates"]
                   ["wilcoxon_two_sided"])
        raw.append(rc_tost(a)["candidates"]["tost"])
    adjusted = _holm(raw)
    idx = members.index((arch, analysis))
    return {"candidates": {"holm_adjusted": adjusted[idx]},
            "n": len(members), "raw_p": raw[idx],
            "family_members": [f"{a}.{kind}" for a, kind in members]}


def _cuda_mitigation_values(arch: str, key: str, *, legacy_conditional: bool = False):
    """Recompute one cross-hardware endpoint from the frozen CUDA predictions.

    ``legacy_conditional`` exists only to reproduce the explicitly labelled
    sensitivity calculation in the manuscript.  It emulates the historical
    bug that averaged whichever polarity strata survived.  The strict path
    raises on an empty stratum and is the only path suitable for a formal macro
    endpoint.
    """
    load_items, scores = _load_stratified()
    rows, ctx, conflicting = load_items()
    expect = {(r["fact_id"], r["variant"]) for r in rows}
    out = {"baseline": [], "augmented": []}
    for condition in out:
        for seed in MITIG_SEEDS:
            path = (REPO / "outputs/intervention/mitigation_preds" /
                    f"{arch}_{condition}_seed{seed}.csv")
            preds = load_preds_strict(path, expect_keys=expect)
            pred_of = lambda r, pr=preds: pr[(r["fact_id"], r["variant"])]
            if key == "cond_macro_cce":
                bare = {fid for fid, gold in ctx.items()
                        if gold in ("positive", "negative")
                        and preds[(fid, "none")] == gold}
                sc = scores(conflicting, ctx, pred_of, bare)
                value = sc["macro_cce"]
                if not math.isfinite(value) and legacy_conditional:
                    present = [v["cce"] for v in sc["per_polarity"].values()
                               if v["n"] > 0]
                    value = mean(present) if present else float("nan")
            else:
                sc = scores(conflicting, ctx, pred_of)
                if key == "cce_neg":
                    value = sc["per_polarity"]["negative"]["cce"]
                elif key == "cce_pos":
                    value = sc["per_polarity"]["positive"]["cce"]
                else:
                    value = sc[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise InputContractError(
                    f"CUDA {arch} {condition} seed {seed}: {key} is undefined")
            out[condition].append(value)
    return out["baseline"], out["augmented"]


def rc_cuda_mitigation(arch: str, key: str):
    b, a = _cuda_mitigation_values(arch, key)
    return {"candidates": _candidates_paired(b, a), "n": len(b),
            "base_mean": mean(b), "aug_mean": mean(a)}


def rc_cuda_legacy_holm(arch: str, key: str):
    """Mechanical six-value sensitivity using the invalid legacy conditional
    aggregation.  Its distinct test name prevents it being mistaken for a
    formally valid Holm-adjusted replication family."""
    members = [(a, k) for a in ("bert", "roberta")
               for k in ("macro_cce", "cond_macro_cce", "macro_cr")]
    raw = []
    for member_arch, member_key in members:
        b, a = _cuda_mitigation_values(
            member_arch, member_key, legacy_conditional=(member_key == "cond_macro_cce"))
        raw.append(_candidates_paired(b, a)["wilcoxon_two_sided"])
    idx = members.index((arch, key))
    return {"candidates": {"mechanical_legacy_holm": _holm(raw)[idx]},
            "n": len(members), "raw_p": raw[idx],
            "warning": "not a formal family: legacy conditional member has empty strata"}


# ---------------------------------------------------------------------------
# The registry. One entry per scientific claim; `occurrences` lists EVERY place
# the paper restates it, each keyed to its own file and regex.
# ---------------------------------------------------------------------------
EN = "docs/manuscript.tex"
ZH = "docs/manuscript_zh.md"
CL = "docs/cover_letter.md"


def C(claim_id, **kw):
    kw["claim_id"] = claim_id
    kw.setdefault("kind", "p")
    kw.setdefault("adjustment", "raw")
    kw.setdefault("family_id", "unadjusted")
    kw.setdefault("exemption", None)
    kw.setdefault("precision", 3)
    return kw


CLAIMS = [
    # --- stratified macro-CCE vs the constant pos/neg baseline -------------
    C("S1.macroCCE.bert", value=1.000, stated_test="wilcoxon_two_sided",
      sidedness="two-sided", family_id="F1_stratified_baseline",
      recompute=("rc_macro_cce_vs_baseline", ("bert",)),
      semantics="BERT five-seed macro-CCE vs the constant positive/negative predictor (0.500)",
      occurrences=[
          (EN, r"BERT \$0\.501\$, \$p\{=\}(?P<v>[0-9.]+)\$", "abstract"),
          (EN, r"BERT's macro-CCE of \$0\.501\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\)", "sec:stratified"),
          (EN, r"macro-CCE of \$0\.501\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\) for BERT", "discussion"),
          (ZH, r"0\.501（p=(?P<v>[0-9.]+)）", "zh results"),
      ]),
    C("S1.macroCCE.extended", value=0.625, stated_test="wilcoxon_two_sided",
      sidedness="two-sided", family_id="F1_stratified_baseline",
      recompute=("rc_macro_cce_vs_baseline", ("extended",)),
      semantics="aspect-BERT five-seed macro-CCE vs 0.500",
      occurrences=[
          (EN, r"aspect-BERT's \$0\.439\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\)", "sec:stratified"),
          (EN, r"\$0\.439\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\) for aspect-BERT", "discussion"),
          (ZH, r"0\.439（p=(?P<v>[0-9.]+)）", "zh results"),
      ]),
    C("S1.macroCCE.roberta", value=0.0625, precision=4, stated_test="wilcoxon_two_sided",
      sidedness="two-sided", family_id="F1_stratified_baseline",
      recompute=("rc_macro_cce_vs_baseline", ("roberta",)),
      semantics="RoBERTa five-seed macro-CCE vs 0.500",
      occurrences=[
          (EN, r"\(\$p\{=\}(?P<v>[0-9.]+)\$, the two-sided five-seed exact floor\)", "sec:stratified"),
          (EN, r"\$0\.631\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\) for RoBERTa", "discussion"),
          (ZH, r"0\.631（p=(?P<v>[0-9.]+)）", "zh results"),
      ]),
    C("S1.macroCCE.roberta.exploratory_t", value=0.026, stated_test="ttest_one_sample",
      sidedness="two-sided", family_id="EXCLUDED_exploratory",
      recompute=("rc_macro_cce_vs_baseline", ("roberta",)),
      semantics="RoBERTa exploratory one-sample t-test, explicitly NOT prespecified",
      occurrences=[
          (EN, r"\$t\{=\}\+3\.46\$, \$p\{=\}(?P<v>[0-9.]+)\$", "sec:stratified"),
          (EN, r"suggests a difference, \$p\{=\}(?P<v>[0-9.]+)\$", "discussion"),
          (ZH, r"探索性单样本t检验[^。]*?p=(?P<v>[0-9.]+)", "zh results"),
      ]),

    # --- RQ1 directional comparisons --------------------------------------
    C("S2.pooledCR_vs_gpt4o", value=0.031, stated_test="wilcoxon_one_sided_less",
      sidedness="one-sided", family_id="F2_rq1_directional_unadjusted",
      recompute=("rc_pooled_cr_vs_gpt4o_all", ()),
      semantics=("pooled context retention: EVERY fine-tuned architecture, at every one of "
                 "the five seeds, below the fixed GPT-4o reference. The manuscript asserts "
                 "this for all three architectures, so all three are recomputed and the "
                 "WORST (largest) one-sided p is the one checked -- an earlier version "
                 "recomputed BERT only and pointed at a check named S2.aux that never "
                 "existed."),
      occurrences=[
          (EN, r"significantly lower than GPT-4o across all five seeds \(one-sided "
               r"\$p\{=\}(?P<v>[0-9.]+)\$, unadjusted\)", "sec:results-rq1"),
      ]),
    C("S2.flipRate_vs_vader", value=0.031, stated_test="wilcoxon_one_sided_less",
      sidedness="one-sided", family_id="F2_rq1_directional_unadjusted",
      recompute=None,
      exemption=("UNVERIFIED: no per-item VADER predictions exist under "
                 "outputs/intervention/preds/. outputs/intervention/graded/vader.json is a "
                 "graded-probe aggregate for a different probe and is NOT a substitute. "
                 "Rebuilding VADER from frozen text would be a version-conditional "
                 "reconstruction, not provenance for the historical run, so this claim "
                 "stays UNVERIFIED rather than being marked PASS."),
      semantics="flip rate, every fine-tuned seed below the VADER reference",
      occurrences=[
          (EN, r"one-sided Wilcoxon \$p\{=\}(?P<v>[0-9.]+)\$ for each architecture",
           "sec:results-rq1"),
          (ZH, r"单侧Wilcoxon检验均p=(?P<v>[0-9.]+)", "zh results"),
      ]),
    C("S2.flipRate_bert_vs_extended", value=0.81, precision=2, stated_test="wilcoxon_two_sided",
      sidedness="two-sided", family_id="F2_rq1_directional_unadjusted",
      recompute=("rc_flip_rate_pair", ()),
      semantics="BERT vs aspect-BERT flip rate, paired over five seeds",
      occurrences=[
          (EN, r"no significant flip-rate difference under this unadjusted test "
               r"\(\$p\{=\}(?P<v>[0-9.]+)\$\)", "sec:rq3"),
          (ZH, r"翻转率差异不显著（未校正p=(?P<v>[0-9.]+)）", "zh"),
      ]),

    C("S2.flipRate_roberta_vs_bert", value=0.062, stated_test="wilcoxon_two_sided",
      sidedness="two-sided", family_id="F2_rq1_directional_unadjusted",
      recompute=("rc_flip_rate_roberta_vs_bert", ()),
      semantics=("RoBERTa vs BERT flip rate, paired over five seeds; the paper reports it "
                 "as reaching only the five-seed two-sided exact floor"),
      occurrences=[
          (EN, r"reached only the five-seed exact floor \(\$p\{=\}(?P<v>[0-9.]+)\$, unadjusted\)",
           "sec:rq3"),
          (EN, r"RoBERTa flip rate \$p\{=\}(?P<v>[0-9.]+)\$", "limitations"),
          (ZH, r"五种子双侧检验为p=(?P<v>[0-9.]+)", "zh"),
          (ZH, r"p=(?P<v>[0-9.]+)等边界结果可能随联合估计改变", "zh limitations"),
      ]),
    # --- historical, not recomputable -------------------------------------
    C("S6.historical_roberta_TOST", value=0.043, stated_test="tost",
      sidedness="two one-sided", family_id="F0_superseded", recompute=None,
      exemption=("UNVERIFIED: the first RoBERTa mitigation run's per-seed macro-F1 was "
                 "never persisted (outputs/ is gitignored), so this exact value cannot be "
                 "recomputed from any surviving artifact. The manuscript reports it "
                 "precisely as a result that did NOT replicate. Registered so that the "
                 "value cannot drift unnoticed and so that its status is visible."),
      semantics="historical RoBERTa TOST equivalence, first mitigation run",
      occurrences=[
          (EN, r"earlier equivalence result \(\$p\{=\}(?P<v>[0-9.]+)\$\)", "abstract"),
          (EN, r"within \$\\pm0\.05\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\)''", "sec:mitigation"),
          (EN, r"\$\\pm0\.05\$ \(\$p\{=\}(?P<v>[0-9.]+)\$, equivalence declared\)", "limitations"),
          (EN, r"equivalence established in the initial run \(\$p\{=\}(?P<v>[0-9.]+)\$\)",
           "sec:mitigation summary"),
          (ZH, r"初次运行曾在同一等价界值内通过TOST（p=(?P<v>[0-9.]+)）", "zh"),
      ]),

    # --- confidence intervals (task book s6) ------------------------------
    C("CI.tost90.bert", kind="ci", value=(0.010, 0.064), level=0.90,
      stated_test="tost", method="paired-t on seed differences",
      resampling_unit="training seed (n=10), analytic -- not resampled",
      family_id="F4_accuracy", recompute=("rc_tost", ("bert",)),
      semantics="BERT in-domain macro-F1 mean paired difference, 90% CI",
      occurrences=[
          (EN, r"90\\% CI \$\[\+(?P<lo>[0-9.]+),\+(?P<hi>[0-9.]+)\]\$", "sec:mitigation"),
          (ZH, r"90%置信区间为\[(?P<lo>[0-9.]+)，(?P<hi>[0-9.]+)\]", "zh mitigation"),
      ]),
    C("CI.tost90.roberta", kind="ci", value=(-0.087, -0.011), level=0.90,
      stated_test="tost", method="paired-t on seed differences",
      resampling_unit="training seed (n=10), analytic -- not resampled",
      family_id="F4_accuracy", recompute=("rc_tost", ("roberta",)),
      semantics="RoBERTa in-domain macro-F1 mean paired difference, 90% CI (rerun)",
      occurrences=[
          (EN, r"90\\% CI \$\[-(?P<lo>[0-9.]+),-(?P<hi>[0-9.]+)\]\$", "sec:mitigation"),
          (EN, r"\$90\\%\$ CI \$\[-(?P<lo>[0-9.]+),-(?P<hi>[0-9.]+)\]\$", "limitations"),
          (ZH, r"90%置信区间为\[\u2212(?P<lo>[0-9.]+)，\u2212(?P<hi>[0-9.]+)\]", "zh mitigation"),
      ]),
    C("CI.vader_fr95", kind="ci", value=(0.823, 0.924), level=0.95,
      stated_test="cluster bootstrap over facts", method="percentile bootstrap",
      resampling_unit="fact (B=2000, seed 42)", family_id="F2_rq1_directional_unadjusted",
      recompute=None,
      exemption=("UNVERIFIED: needs per-item VADER predictions, which do not exist under "
                 "outputs/intervention/preds/ (see S2.flipRate_vs_vader). Registered so "
                 "the bounds, level, and resampling unit cannot drift unnoticed."),
      semantics="VADER flip rate, 95% cluster-bootstrap CI over facts",
      occurrences=[
          (EN, r"VADER 95\\% cluster-bootstrap CI \$\[(?P<lo>[0-9.]+),(?P<hi>[0-9.]+)\]\$",
           "sec:results-rq1"),
          (ZH, r"VADER的95%置信区间为\[(?P<lo>[0-9.]+)，(?P<hi>[0-9.]+)\]", "zh"),
      ]),
]



# ---------------------------------------------------------------------------
# Mitigation claims and Table VII cells
# ---------------------------------------------------------------------------
# A table cell is owned by the span of its named numeric capture, never by an
# entire row. This lets the backward scanner prove that each of the 26 numeric
# p cells has exactly one claim owner.
_ARROW_CELL = r"(?:\$(?:\\mathbf\{)?[0-9.]+\\to[0-9.]+\}?\$|---)"
_P_CELL = r"(?:\$(?:\\mathbf\{)?[0-9.]+\}?\$|---)"
_P_CAPTURE = r"\$(?:\\mathbf\{)?(?P<v>[0-9.]+)\}?\$"


def table_p_occ(row_pattern: str, slot: int, where: str):
    """Return one exact Table VII occurrence. ``slot`` indexes the seven cells
    after the endpoint: B arrow/raw/adj, R arrow/raw/adj, family."""
    cells = [_ARROW_CELL, _P_CELL, _P_CELL, _ARROW_CELL, _P_CELL, _P_CELL,
             r"\\textsf\{[RAd]\}"]
    cells[slot] = _P_CAPTURE
    pattern = row_pattern + r"\s*&\s*" + r"\s*&\s*".join(cells) + r"\s*\\\\"
    return (EN, pattern, where)


_ROW_PATTERNS = {
    "pooled_cce": r"pooled CCE",
    "macro_cce": r"\\textbf\{macro-CCE\}",
    "cond_macro_cce": r"cond\.\\ macro-CCE",
    "macro_cr": r"macro-CR",
    "cce_neg": r"neg-fact CCE",
    "cce_pos": r"pos-fact CCE",
    "test_macro_f1": r"in-domain macro-F1",
    "tost": r"TOST equivalence",
}
_SLOT = {("bert", "raw"): 1, ("bert", "adjusted"): 2,
         ("roberta", "raw"): 4, ("roberta", "adjusted"): 5}

# Descriptive rows have raw p values for transparency but carry no significance
# claim and therefore no adjusted cells.
for _key, _vals in {
    "pooled_cce": {"bert": 0.006, "roberta": 0.002},
    "cce_neg": {"bert": 0.023, "roberta": 0.020},
    "cce_pos": {"bert": 0.109, "roberta": 0.004},
}.items():
    for _arch, _value in _vals.items():
        CLAIMS.append(C(
            f"T.{_key}.{_arch}.raw", value=_value,
            stated_test="wilcoxon_two_sided", sidedness="two-sided",
            family_id="D_descriptive_unadjusted", adjustment="raw, descriptive",
            recompute=("rc_mitigation", (_arch, _key)),
            semantics=(f"Table VII {_arch} {_key} raw paired Wilcoxon; "
                       "descriptive, no significance claim"),
            occurrences=[table_p_occ(_ROW_PATTERNS[_key], _SLOT[(_arch, "raw")],
                                     f"tab:mitig {_key} / {_arch} / raw")]))

# Six-test cue-reliance family: three endpoints across both architectures.
_R_VALUES = {
    "macro_cce": {"bert": (0.002, 0.012), "roberta": (0.002, 0.012)},
    "cond_macro_cce": {"bert": (0.002, 0.012), "roberta": (0.002, 0.012)},
    "macro_cr": {"bert": (0.193, 0.193), "roberta": (0.002, 0.012)},
}
_R_STEM = {"macro_cce": "macroCCE", "cond_macro_cce": "conditionalMacroCCE",
           "macro_cr": "macroCR"}
for _key, _arches in _R_VALUES.items():
    for _arch, (_raw, _adj) in _arches.items():
        CLAIMS.append(C(
            f"S3.{_R_STEM[_key]}.{_arch}.raw", value=_raw,
            stated_test="wilcoxon_two_sided", sidedness="two-sided",
            family_id="M_cue_reliance_6", adjustment="raw",
            recompute=("rc_mitigation", (_arch, _key)),
            semantics=(f"Retained Apple-MPS reanalysis {_arch} {_key}, ten paired seeds; "
                       + ("numerically recomputable from the stored aggregate but provenance/"
                          "construct status is PARTIAL because per-polarity counts were not retained"
                          if _key == "cond_macro_cce" else "registered cue-reliance endpoint")),
            occurrences=[table_p_occ(_ROW_PATTERNS[_key], _SLOT[(_arch, "raw")],
                                     f"tab:mitig {_key} / {_arch} / raw")]))
        CLAIMS.append(C(
            f"S3.{_R_STEM[_key]}.{_arch}.adjusted", value=_adj,
            stated_test="holm_adjusted", sidedness="two-sided family adjustment",
            family_id="M_cue_reliance_6", adjustment="Holm",
            recompute=("rc_mitigation_holm", (_arch, _key)),
            semantics=(f"Holm-adjusted retained Apple-MPS reanalysis {_arch} {_key} in the "
                       "six-test cue-reliance family"),
            occurrences=[table_p_occ(_ROW_PATTERNS[_key], _SLOT[(_arch, "adjusted")],
                                     f"tab:mitig {_key} / {_arch} / adjusted")]))

# Four-test in-domain accuracy family: two differences and two TOST tests.
_A_VALUES = {
    ("bert", "difference"): (0.020, 0.078),
    ("roberta", "difference"): (0.037, 0.111),
    ("bert", "tost"): (0.198, 0.395),
    ("roberta", "tost"): (0.488, 0.488),
}
for (_arch, _analysis), (_raw, _adj) in _A_VALUES.items():
    _rowkey = "test_macro_f1" if _analysis == "difference" else "tost"
    _id_analysis = "difference" if _analysis == "difference" else "TOST"
    _raw_fn = ("rc_mitigation", (_arch, "test_macro_f1")) if _analysis == "difference" \
        else ("rc_tost", (_arch,))
    _raw_test = "wilcoxon_two_sided" if _analysis == "difference" else "tost"
    CLAIMS.append(C(
        f"S4.f1_{_id_analysis}.{_arch}.raw", value=_raw,
        stated_test=_raw_test,
        sidedness="two-sided" if _analysis == "difference" else "two one-sided",
        family_id="F_accuracy_4", adjustment="raw", recompute=_raw_fn,
        semantics=f"Original-record {_arch} in-domain macro-F1 {_analysis}, raw p",
        occurrences=[table_p_occ(_ROW_PATTERNS[_rowkey], _SLOT[(_arch, "raw")],
                                 f"tab:mitig {_analysis} / {_arch} / raw")]))
    CLAIMS.append(C(
        f"S4.f1_{_id_analysis}.{_arch}.adjusted", value=_adj,
        stated_test="holm_adjusted", sidedness="family adjustment",
        family_id="F_accuracy_4", adjustment="Holm",
        recompute=("rc_accuracy_holm", (_arch, _analysis)),
        semantics=f"Holm-adjusted {_arch} in-domain macro-F1 {_analysis}",
        occurrences=[table_p_occ(_ROW_PATTERNS[_rowkey], _SLOT[(_arch, "adjusted")],
                                 f"tab:mitig {_analysis} / {_arch} / adjusted")]))

# Cross-hardware sensitivity statements. The raw macro-CR value is valid on its
# own. The adjusted value intentionally uses a distinct test identity because
# the six-value legacy family contains an invalid conditional-macro member.
CLAIMS.extend([
    C("S5.cuda_macroCR.bert.raw", value=0.027,
      stated_test="wilcoxon_two_sided", sidedness="two-sided",
      family_id="CUDA_sensitivity_not_formal_family", adjustment="raw",
      recompute=("rc_cuda_mitigation", ("bert", "macro_cr")),
      semantics="CUDA BERT macro-CR raw paired Wilcoxon sensitivity result",
      occurrences=[
          (EN, r"BERT macro-CR changes from raw \$p\{=\}0\.193\$ in the retained "
               r"Apple-MPS reanalysis record to raw "
               r"\$p\{=\}(?P<v>[0-9.]+)\$ on CUDA", "CUDA raw sensitivity")]),
    C("S5.cuda_macroCR.bert.mechanical_adjusted", value=0.055,
      stated_test="mechanical_legacy_holm", sidedness="family sensitivity",
      family_id="CUDA_sensitivity_not_formal_family", adjustment="mechanical legacy Holm",
      recompute=("rc_cuda_legacy_holm", ("bert", "macro_cr")),
      semantics=("Mechanical sensitivity only; not a formal corrected replication result "
                 "because the legacy conditional member contains empty strata"),
      occurrences=[
          (EN, r"gives \$p_\{\\mathrm\{adj\}\}\{=\}(?P<v>[0-9.]+)\$ for CUDA macro-CR",
           "CUDA mechanical Holm sensitivity")]),
])



def _claim(claim_id: str) -> dict:
    return next(c for c in CLAIMS if c["claim_id"] == claim_id)


def _add_occ(claim_id: str, *occurrences) -> None:
    _claim(claim_id)["occurrences"].extend(occurrences)



_MD_ARROW_CELL = r"(?:(?:\*\*)?[0-9.]+→[0-9.]+(?:\*\*)?|—)"
_MD_P_CELL = r"(?:(?:\*\*)?[0-9.]+(?:\*\*)?|—)"
_MD_P_CAPTURE = r"(?:\*\*)?(?P<v>[0-9.]+)(?:\*\*)?"
_MD_ROWS = {
    "pooled_cce": r"合并\s*CCE",
    "macro_cce": r"\*\*宏平均\s*CCE\*\*",
    "cond_macro_cce": r"条件宏平均\s*CCE（裸事实判对）",
    "macro_cr": r"宏平均\s*CR",
    "cce_neg": r"负面事实\s*CCE",
    "cce_pos": r"正面事实\s*CCE",
    "test_macro_f1": r"域内宏平均F₁",
    "tost": r"TOST等价性",
}


def markdown_p_occ(row_pattern: str, slot: int, where: str):
    cells = [_MD_ARROW_CELL, _MD_P_CELL, _MD_P_CELL, _MD_ARROW_CELL,
             _MD_P_CELL, _MD_P_CELL, r"[RAd]"]
    cells[slot] = _MD_P_CAPTURE
    h = r"[ \t]*"
    pattern = (r"(?m)^" + h + r"\|" + h + row_pattern + h + r"\|" + h
               + (h + r"\|" + h).join(cells) + h + r"\|" + h + r"$")
    return (ZH, pattern, where)


for _key in ("pooled_cce", "cce_neg", "cce_pos"):
    for _arch in ("bert", "roberta"):
        _add_occ(f"T.{_key}.{_arch}.raw",
                 markdown_p_occ(_MD_ROWS[_key], _SLOT[(_arch, "raw")],
                                f"zh tab:mitig {_key} / {_arch} / raw"))
for _key in ("macro_cce", "cond_macro_cce", "macro_cr"):
    for _arch in ("bert", "roberta"):
        _stem = _R_STEM[_key]
        _add_occ(f"S3.{_stem}.{_arch}.raw",
                 markdown_p_occ(_MD_ROWS[_key], _SLOT[(_arch, "raw")],
                                f"zh tab:mitig {_key} / {_arch} / raw"))
        _add_occ(f"S3.{_stem}.{_arch}.adjusted",
                 markdown_p_occ(_MD_ROWS[_key], _SLOT[(_arch, "adjusted")],
                                f"zh tab:mitig {_key} / {_arch} / adjusted"))
for (_arch, _analysis) in _A_VALUES:
    _rowkey = "test_macro_f1" if _analysis == "difference" else "tost"
    _id_analysis = "difference" if _analysis == "difference" else "TOST"
    _add_occ(f"S4.f1_{_id_analysis}.{_arch}.raw",
             markdown_p_occ(_MD_ROWS[_rowkey], _SLOT[(_arch, "raw")],
                            f"zh tab:mitig {_analysis} / {_arch} / raw"))
    _add_occ(f"S4.f1_{_id_analysis}.{_arch}.adjusted",
             markdown_p_occ(_MD_ROWS[_rowkey], _SLOT[(_arch, "adjusted")],
                            f"zh tab:mitig {_analysis} / {_arch} / adjusted"))

# Shared prose statements are owned once even when they report the same value
# for both architectures. The second architecture is still independently
# recomputed and owns its own table cell.
_add_occ(
    "S3.macroCCE.bert.raw",
    (EN, r"each raw \$p\{=\}(?P<v>[0-9.]+)\$", "shared macro-CCE raw prose", 4),
    (ZH, r"两者原始p=(?P<v>[0-9.]+)", "zh abstract macro-CCE raw"),
    (ZH, r"两者的原始p值均为(?P<v>[0-9.]+)", "zh mitigation macro-CCE raw"),
    (CL, r"\(raw p=(?P<v>[0-9.]+) and Holm-adjusted", "cover macro-CCE raw"),
)
_add_occ(
    "S3.macroCCE.bert.adjusted",
    (EN, r"each raw \$p\{=\}0\.002\$, Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$ "
         r"in (?:the disclosed post-data six-test family|the six-test cue-reliance family)",
     "abstract/contribution macro-CCE adjusted", 2),
    (EN, r"each raw \$p\{=\}0\.002\$; each Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$ "
         r"within family", "results macro-CCE adjusted"),
    (EN, r"each raw \$p\{=\}0\.002\$, Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$\)",
     "limitations macro-CCE adjusted"),
    (ZH, r"Holm调整p=(?P<v>[0-9.]+)", "zh abstract macro-CCE adjusted"),
    (ZH, r"Holm校正后均为(?P<v>[0-9.]+)", "zh mitigation macro-CCE adjusted"),
    (CL, r"Holm-adjusted p=(?P<v>[0-9.]+) for each architecture",
     "cover macro-CCE adjusted"),
)
_add_occ(
    "S3.conditionalMacroCCE.bert.adjusted",
    (EN, r"mechanically Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$ for each architecture",
     "original conditional aggregate sensitivity"),
    (ZH, r"机械执行同一Holm校正后的p值均为(?P<v>[0-9.]+)",
     "zh original conditional aggregate sensitivity"),
)
_add_occ(
    "S3.macroCR.bert.raw",
    (EN, r"BERT macro-CR changes from raw \$p\{=\}(?P<v>[0-9.]+)\$ in the retained "
         r"Apple-MPS reanalysis record",
     "Apple-MPS BERT macro-CR in CUDA comparison"),
    (ZH, r"BERT宏平均CR的原始p值由留存Apple MPS再分析记录的(?P<v>[0-9.]+)变为",
     "zh Apple-MPS BERT macro-CR"),
)

# Current accuracy results. A phrase such as "raw and adjusted p=0.488"
# has one printed expression and therefore one owner; the adjusted value is
# independently owned and checked in Table VII and its explicit restatements.
_add_occ(
    "S4.f1_difference.bert.raw",
    (EN, r"paired Wilcoxon value is raw \$p\{=\}(?P<v>[0-9.]+)\$ but",
     "BERT F1 difference raw"),
    (ZH, r"BERT由0\.669降至0\.632，差异检验的原始p值为(?P<v>[0-9.]+)",
     "zh BERT F1 difference raw"),
)
_add_occ(
    "S4.f1_difference.bert.adjusted",
    (EN, r"but Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$", "BERT F1 adjusted"),
    (EN, r"neither difference test remains significant[^\n]*?\(\$p_\{\\mathrm\{adj\}\}\{=\}"
         r"(?P<v>[0-9.]+)\$ and", "BERT F1 adjusted summary"),
    (ZH, r"Holm调整p值为(?P<v>[0-9.]+)；差值", "zh BERT F1 adjusted"),
    (CL, r"Holm correction \(BERT adjusted p=(?P<v>[0-9.]+);",
     "cover BERT F1 adjusted"),
)
_add_occ(
    "S4.f1_difference.roberta.raw",
    (EN, r"current difference test is raw \$p\{=\}(?P<v>[0-9.]+)\$ and",
     "RoBERTa F1 difference raw"),
    (ZH, r"RoBERTa由0\.619升至0\.669，差异检验的原始p值为(?P<v>[0-9.]+)",
     "zh RoBERTa F1 difference raw"),
)
_add_occ(
    "S4.f1_difference.roberta.adjusted",
    (EN, r"current difference test is raw \$p\{=\}0\.037\$ and Holm-adjusted "
         r"\$p\{=\}(?P<v>[0-9.]+)\$", "RoBERTa F1 adjusted"),
    (ZH, r"RoBERTa[^。]*?调整p值为(?P<v>[0-9.]+)；\$d=", "zh RoBERTa F1 adjusted"),
    (CL, r"BERT adjusted p=0\.078; RoBERTa adjusted p=(?P<v>[0-9.]+)\), and",
     "cover RoBERTa F1 adjusted"),
)
_add_occ(
    "S4.f1_TOST.bert.raw",
    (EN, r"equivalence not established \(raw \$p\{=\}(?P<v>[0-9.]+)\$, Holm-adjusted",
     "BERT TOST raw"),
    (ZH, r"TOST的原始／调整p值为(?P<v>[0-9.]+)／0\.395",
     "zh BERT TOST raw"),
)
_add_occ(
    "S4.f1_TOST.bert.adjusted",
    (EN, r"raw \$p\{=\}0\.198\$, Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$",
     "BERT TOST adjusted"),
    (EN, r"neither current TOST establishes equivalence \(\$p_\{\\mathrm\{adj\}\}\{=\}"
         r"(?P<v>[0-9.]+)\$ and", "BERT TOST adjusted summary"),
    (ZH, r"TOST的原始／调整p值为0\.198／(?P<v>[0-9.]+)",
     "zh BERT TOST adjusted"),
    (CL, r"TOST establishes equivalence \(BERT adjusted p=(?P<v>[0-9.]+); "
         r"RoBERTa adjusted p=0\.488",
     "cover BERT TOST adjusted"),
)
_add_occ(
    "S4.f1_TOST.roberta.raw",
    (EN, r"was not reproduced in the retained record \(raw and Holm-adjusted \$p\{=\}(?P<v>[0-9.]+)\$",
     "abstract RoBERTa TOST current", 1),
    (EN, r"equivalence not established\} \(raw and Holm-adjusted \$p\{=\}"
         r"(?P<v>[0-9.]+)\$\)", "RoBERTa TOST current result"),
    (EN, r"\[-0\.087,-0\.011\]\$ \(\$p\{=\}(?P<v>[0-9.]+)\$, equivalence not established",
     "RoBERTa TOST limitation"),
    (ZH, r"TOST的原始／调整p值均为(?P<v>[0-9.]+)", "zh RoBERTa TOST current"),
)
_add_occ(
    "S4.f1_TOST.roberta.adjusted",
    (CL, r"RoBERTa adjusted p=(?P<v>[0-9.]+)\)\.",
     "cover RoBERTa TOST adjusted"),
)

# Update historical anchors to the current, explicit retraction wording.
_hist = _claim("S6.historical_roberta_TOST")
_hist["occurrences"] = [
    (EN, r"earlier equivalence result \(\$p\{=\}(?P<v>[0-9.]+)\$\)", "abstract"),
    (EN, r"within \$\\pm0\.05\$ \(\$p\{=\}(?P<v>[0-9.]+)\$\)''", "sec:mitigation"),
    (EN, r"historical equivalence result \(\$p\{=\}(?P<v>[0-9.]+)\$\)",
     "sec:mitigation summary"),
    (EN, r"within \$\\pm0\.05\$ \(\$p\{=\}(?P<v>[0-9.]+)\$, equivalence declared\)",
     "limitations"),
    (ZH, r"RoBERTa早期历史运行曾在同一界值内通过TOST（p=(?P<v>[0-9.]+)）", "zh"),
]

# Test hook (mutation battery only): claim_id=test_name.
_force = os.environ.get("R16_FORCE_STATED_TEST")
if _force and "=" in _force:
    _cid, _test = _force.split("=", 1)
    for _c in CLAIMS:
        if _c["claim_id"] == _cid:
            _c["stated_test"] = _test
