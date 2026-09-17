"""Retrain the fine-tuned models and dump per-item intervention predictions.

intervention/multiseed.py aggregates metrics but does not persist per-item
predictions, so the polarity-stratified / bare-fact-conditional CCE analysis
(intervention/stratified_cce.py) cannot be run after the fact. This script
retrains the same three architectures over the same seed set with identical
hyperparameters, and writes one predictions CSV per (arch, seed):

    outputs/intervention/preds/{arch}_seed{seed}.csv
    columns: fact_id, variant, pred

It then reports pooled / per-polarity / macro / bare-fact-conditional CCE and
CR, averaged over seeds, so the class-prior confound in pooled CCE can be
quantified for the fine-tuned models the way it already is for VADER.

Run from repo root:  python3 intervention/stratified_multiseed.py
"""
import sys, csv, json, math, os, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import ABSADataset, load_csv
from src.data.extended_dataset import ExtendedABSADataset
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.extended_bert import ExtendedBertABSA
from src.models.robertaabsa import RobertaABSA
from intervention import models as M
from intervention.stratified_cce import load_items, scores, report

REPO = Path(os.environ.get(
    "R16_REPO_OVERRIDE", Path(__file__).resolve().parents[1])).resolve()

SEEDS = [42, 1, 7, 2024, 123]
DEVICE = M.DEVICE
EPOCHS, BATCH, LR, MAXLEN = 5, 16, 2e-5, 128
WEIGHTS = torch.tensor([1.0, 13.7, 17.0], device=DEVICE)

ARCHES = {
    "bert":     (BertABSA, ABSADataset, True),
    "extended": (ExtendedBertABSA, ExtendedABSADataset, True),
    "roberta":  (RobertaABSA, RobertaABSADataset, False),
}

OUT = REPO / "outputs/intervention/preds"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    try:
        torch.mps.manual_seed(s)
    except Exception:
        pass


def train_one(ModelCls, DsCls, tti, seed):
    set_seed(seed)
    train_dl = DataLoader(DsCls(load_csv(REPO / "data/final/train.csv"), max_len=MAXLEN),
                          batch_size=BATCH, shuffle=True)
    model = ModelCls().to(DEVICE)
    opt = AdamW(model.parameters(), lr=LR)
    total = len(train_dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, total // 10, total)
    crit = torch.nn.CrossEntropyLoss(weight=WEIGHTS)
    model.train()
    for _ in range(EPOCHS):
        for b in train_dl:
            opt.zero_grad()
            args = [b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)]
            if tti:
                args.append(b["token_type_ids"].to(DEVICE))
            loss = crit(model(*args), b["label"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model


def mean_std(metric, xs, seeds=SEEDS):
    """Aggregate all declared seeds or mark the endpoint not assessable.

    Dropping NaNs changes the estimand after seeing the data.  The structured
    result keeps the missing seed identities visible and never computes a
    complete-case replacement silently.
    """
    if len(xs) != len(seeds):
        raise ValueError(f"{metric}: expected {len(seeds)} values, found {len(xs)}")
    invalid_seeds = [seed for seed, x in zip(seeds, xs)
                     if not math.isfinite(float(x))]
    if invalid_seeds:
        return {
            "status": "NOT_ASSESSABLE",
            "reason": "one or more declared seeds have an undefined metric",
            "n_expected": len(seeds),
            "n_valid": len(seeds) - len(invalid_seeds),
            "invalid_seeds": invalid_seeds,
            "mean": None,
            "std": None,
        }
    return {
        "status": "ASSESSED",
        "reason": None,
        "n_expected": len(seeds),
        "n_valid": len(seeds),
        "invalid_seeds": [],
        "mean": float(np.mean(xs)),
        "std": float(np.std(xs)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ctx, conflicting = load_items()
    with (REPO / "data/intervention.csv").open(encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))

    summary = {}
    for arch, (Mc, Ds, tti) in ARCHES.items():
        per_seed = []
        for seed in SEEDS:
            path = OUT / f"{arch}_seed{seed}.csv"
            if path.exists():
                print(f"[{arch} seed{seed}] cached", flush=True)
            else:
                print(f"[{arch} seed{seed}] training...", flush=True)
                model = train_one(Mc, Ds, tti, seed)
                wrapper = M._NeuralModel(model, Ds, tti, arch)
                with path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["fact_id", "variant", "pred"])
                    w.writeheader()
                    for r in all_rows:
                        lab, _ = wrapper.predict(r["text"], "overall")
                        w.writerow({"fact_id": r["fact_id"], "variant": r["variant"],
                                    "pred": lab})
                del model, wrapper

            preds = {(r["fact_id"], r["variant"]): r["pred"]
                     for r in csv.DictReader(open(path, encoding="utf-8"))}
            bare_correct = {fid for fid, c in ctx.items()
                            if c in ("positive", "negative")
                            and preds.get((fid, "none")) == c}
            pred_of = lambda r: preds.get((r["fact_id"], r["variant"]))
            s_all = scores(conflicting, ctx, pred_of)
            s_cond = scores(conflicting, ctx, pred_of, bare_correct)
            per_seed.append({"all": s_all, "cond": s_cond,
                             "n_bare_correct": len(bare_correct)})
            print(f"  pooled={s_all['pooled_cce']:.3f} macro={s_all['macro_cce']:.3f} "
                  f"cond_macro={s_cond['macro_cce']:.3f} "
                  f"(bare-correct facts={len(bare_correct)})", flush=True)

        agg = {}
        for scope in ("all", "cond"):
            for key in ("pooled_cce", "macro_cce", "pooled_cr", "macro_cr"):
                agg[f"{scope}_{key}"] = mean_std(
                    f"{arch}.{scope}.{key}", [p[scope][key] for p in per_seed])
            for pol in ("negative", "positive"):
                agg[f"{scope}_cce_{pol}"] = mean_std(
                    f"{arch}.{scope}.cce_{pol}",
                    [p[scope]["per_polarity"].get(pol, {}).get("cce", float("nan"))
                     for p in per_seed])
        agg["n_bare_correct"] = mean_std(
            f"{arch}.n_bare_correct", [p["n_bare_correct"] for p in per_seed])
        summary[arch] = agg

    dst = REPO / "outputs/intervention/stratified_cce_multiseed.json"
    with dst.open("w", encoding="utf-8") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh,
                  indent=2, allow_nan=False)

    print("\n=== Polarity-stratified CCE, mean+/-std over seeds ===")
    hdr = f"{'arch':10}{'pooled':>16}{'macro':>16}{'neg-fact':>16}{'pos-fact':>16}{'cond-macro':>16}"
    print(hdr); print("-" * len(hdr))
    for arch, a in summary.items():
        def f(k):
            row = a[k]
            if row["status"] != "ASSESSED":
                seeds = ",".join(map(str, row["invalid_seeds"]))
                return f"N/A(seeds:{seeds})"
            return f"{row['mean']:.3f}+/-{row['std']:.3f}"
        print(f"{arch:10}{f('all_pooled_cce'):>16}{f('all_macro_cce'):>16}"
              f"{f('all_cce_negative'):>16}{f('all_cce_positive'):>16}"
              f"{f('cond_macro_cce'):>16}")
    print("\nDegenerate always-positive baseline: pooled=0.692 macro=0.500")
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
