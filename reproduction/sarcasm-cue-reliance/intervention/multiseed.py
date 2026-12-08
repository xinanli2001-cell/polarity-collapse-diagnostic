"""Multi-seed robustness for the intervention study.

For each seed, retrains BERT / Extended-BERT / RoBERTa from scratch (same
hyperparameters as train_*.py), runs the lexical-intervention metrics in memory
(no 438MB checkpoints saved per seed), and records per-seed metrics. Reports
mean +/- std per model per metric so the reliance ordering can be shown robust
to training stochasticity.

Run from repo root:  python3 intervention/multiseed.py
"""
import sys, json, random, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import ABSADataset, ID2LABEL, load_csv
from src.data.extended_dataset import ExtendedABSADataset
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.extended_bert import ExtendedBertABSA
from src.models.robertaabsa import RobertaABSA
from src.evaluation.metrics import compute_metrics
from intervention import models as M
from intervention import metrics as MET

SEEDS = [42, 1, 7, 2024, 123]
DEVICE = M.DEVICE
EPOCHS, BATCH, LR, MAXLEN = 5, 16, 2e-5, 128
WEIGHTS = torch.tensor([1.0, 13.7, 17.0], device=DEVICE)

ARCHES = {
    "bert":     (BertABSA, ABSADataset, True),
    "extended": (ExtendedBertABSA, ExtendedABSADataset, True),
    "roberta":  (RobertaABSA, RobertaABSADataset, False),
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    try:
        torch.mps.manual_seed(s)
    except Exception:
        pass


def train_one(ModelCls, DsCls, tti, seed):
    set_seed(seed)
    train_dl = DataLoader(DsCls(load_csv("data/final/train.csv"), max_len=MAXLEN),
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


DATASETS = {
    "expanded": "data/intervention.csv",
    "natural":  "data/intervention_natural.csv",
}
KEYS = ["flip_rate", "cue_consistency_error", "context_retention", "none_context_acc"]


def load_fact_set(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["fact_id"] = int(r["fact_id"])
    return rows


def predict_recs(model_wrapper, rows):
    return [{**r, **dict(zip(("pred", "proba"),
            model_wrapper.predict(r["text"], "overall")))} for r in rows]


def aggregate(list_of_metric_dicts):
    return {k: {"mean": float(np.mean([m[k] for m in list_of_metric_dicts])),
                "std": float(np.std([m[k] for m in list_of_metric_dicts]))} for k in KEYS}


def main():
    data = {name: load_fact_set(p) for name, p in DATASETS.items()}
    domains = sorted({r.get("domain", "") for r in data["expanded"]} - {""})
    # results[dataset][arch] = list of per-seed overall metric dicts
    results = {ds: {a: [] for a in ARCHES} for ds in DATASETS}
    # per-domain (expanded only): results_dom[domain][arch] = list of per-seed dicts
    results_dom = {d: {a: [] for a in ARCHES} for d in domains}

    for seed in SEEDS:
        print(f"\n===== SEED {seed} =====", flush=True)
        for arch, (Mc, Ds, tti) in ARCHES.items():
            model = train_one(Mc, Ds, tti, seed)
            wrapper = M._NeuralModel(model, Ds, tti, arch)
            for ds_name, rows in data.items():
                recs = predict_recs(wrapper, rows)
                results[ds_name][arch].append(MET.compute(recs))
                if ds_name == "expanded":
                    for d in domains:
                        sub = [r for r in recs if r.get("domain") == d]
                        results_dom[d][arch].append(MET.compute(sub))
            print(f"  {arch:9} exp.flip={results['expanded'][arch][-1]['flip_rate']:.3f} "
                  f"nat.flip={results['natural'][arch][-1]['flip_rate']:.3f}", flush=True)
            del model, wrapper

    agg = {ds: {a: aggregate(results[ds][a]) for a in ARCHES} for ds in DATASETS}
    agg_dom = {d: {a: aggregate(results_dom[d][a]) for a in ARCHES} for d in domains}
    out = Path("outputs/intervention/multiseed_metrics.json")
    json.dump({"seeds": SEEDS, "datasets": DATASETS, "domains": domains,
               "aggregate": agg, "aggregate_by_domain": agg_dom,
               "per_seed": results}, open(out, "w"), indent=2)

    for ds in DATASETS:
        print(f"\n=== Multi-seed [{ds}] (mean +/- std over {len(SEEDS)} seeds) ===")
        header = f"{'metric':24}" + "".join(f"{a:>18}" for a in ARCHES)
        print(header); print("-" * len(header))
        for k in KEYS:
            print(f"{k:24}" + "".join(f"{agg[ds][a][k]['mean']:.3f}+/-{agg[ds][a][k]['std']:.3f}  " for a in ARCHES))
    print(f"\n=== By domain [expanded], flip_rate mean+/-std ===")
    print(f"{'domain':14}" + "".join(f"{a:>18}" for a in ARCHES))
    for d in domains:
        print(f"{d:14}" + "".join(f"{agg_dom[d][a]['flip_rate']['mean']:.3f}+/-{agg_dom[d][a]['flip_rate']['std']:.3f}  " for a in ARCHES))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
