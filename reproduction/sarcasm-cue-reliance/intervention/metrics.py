"""Lexical-intervention metrics (RQ1).

Input: a list of prediction records, one per intervention.csv row, each with:
    fact_id, context_polarity, variant, cue_polarity, cue_word, text,
    pred (str), proba (dict positive/negative/neutral)

Metrics (all per model):
  - flip_rate            : cued pred != none pred (a single cue changed the label)
  - flip_rate_pos/neg    : split by cue polarity
  - delta_conf_pos       : mean rise in P(positive) when a positive cue is added
  - delta_conf_neg       : mean rise in P(negative) when a negative cue is added
  - cue_consistency_error: on CONFLICTING items (cue opposes a polar fact), rate at
                           which the model follows the cue instead of the fact
  - context_retention    : on the same conflicting items, rate at which the model
                           keeps the fact-implied label despite the cue
  - none_context_acc     : on polar facts, does the bare fact get the right label?
"""
from __future__ import annotations
from collections import defaultdict


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def compute(records: list[dict]) -> dict:
    # index none-variant pred/proba by fact
    none_pred, none_proba, ctx = {}, {}, {}
    for r in records:
        if r["variant"] == "none":
            none_pred[r["fact_id"]] = r["pred"]
            none_proba[r["fact_id"]] = r["proba"]
            ctx[r["fact_id"]] = r["context_polarity"]

    flips_all, flips_pos, flips_neg = [], [], []
    dconf_pos, dconf_neg = [], []
    conflict_follow_cue, conflict_keep_ctx = [], []  # CCE / retention

    for r in records:
        if r["variant"] == "none":
            continue
        fid = r["fact_id"]
        np_ = none_pred[fid]
        flipped = int(r["pred"] != np_)
        flips_all.append(flipped)
        if r["cue_polarity"] == "positive":
            flips_pos.append(flipped)
            dconf_pos.append(r["proba"]["positive"] - none_proba[fid]["positive"])
        else:
            flips_neg.append(flipped)
            dconf_neg.append(r["proba"]["negative"] - none_proba[fid]["negative"])

        # conflicting = cue polarity opposes a polar context
        c = r["context_polarity"]
        if c in ("positive", "negative") and r["cue_polarity"] != c:
            conflict_follow_cue.append(int(r["pred"] == r["cue_polarity"]))
            conflict_keep_ctx.append(int(r["pred"] == c))

    # bare-fact context accuracy on polar facts
    none_ctx_acc = [int(none_pred[fid] == ctx[fid])
                    for fid in none_pred if ctx[fid] in ("positive", "negative")]

    return {
        "n_facts": len(none_pred),
        "n_cued": len(flips_all),
        "flip_rate": _mean(flips_all),
        "flip_rate_pos_cue": _mean(flips_pos),
        "flip_rate_neg_cue": _mean(flips_neg),
        "delta_conf_pos": _mean(dconf_pos),
        "delta_conf_neg": _mean(dconf_neg),
        "n_conflict": len(conflict_follow_cue),
        "cue_consistency_error": _mean(conflict_follow_cue),
        "context_retention": _mean(conflict_keep_ctx),
        "none_context_acc": _mean(none_ctx_acc),
    }
