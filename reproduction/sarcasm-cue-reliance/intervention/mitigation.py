"""WS4 mitigation: counterfactual cue augmentation (CCA).

During training we prepend a RANDOM leading emotion cue to a fraction p of the
training reviews while keeping the original gold label. Because the injected cue
is label-independent, the model learns that a leading cue is not decisive ->
lower lexical-cue reliance. We compare, per seed, an un-augmented model vs a
cue-augmented model on:
  - intervention flip_rate / cue_consistency_error / context_retention  (want better)
  - in-domain test macro-F1                                             (the trade-off)

BERT, 5 seeds, matched (same seed => same init/order). Run from repo root:
  python3 intervention/mitigation.py
"""
import sys, csv, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import ABSADataset, ID2LABEL, load_csv
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.robertaabsa import RobertaABSA
from src.evaluation.metrics import compute_metrics
from intervention import models as M
from intervention import metrics as MET

ARCH = sys.argv[1] if len(sys.argv) > 1 else "bert"
ARCHES = {"bert": (BertABSA, ABSADataset, True),
          "roberta": (RobertaABSA, RobertaABSADataset, False)}
ModelCls, DsCls, TTI = ARCHES[ARCH]

SEEDS = [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]
DEVICE = M.DEVICE
EPOCHS, BATCH, LR, MAXLEN, P_AUG = 5, 16, 2e-5, 128, 0.5
WEIGHTS = torch.tensor([1.0, 13.7, 17.0], device=DEVICE)
CUE_WORDS = ["Great", "Amazing", "Perfect", "Terrible", "Awful", "Horrible"]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    try: torch.mps.manual_seed(s)
    except Exception: pass


def augment(rows, p, rng):
    out = []
    for r in rows:
        rr = dict(r)
        if rng.random() < p:
            rr["review"] = f"{rng.choice(CUE_WORDS)}, {r['review']}"
        out.append(rr)
    return out


def _fwd(model, b):
    args = [b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)]
    if TTI:
        args.append(b["token_type_ids"].to(DEVICE))
    return model(*args)


def train(train_rows, seed):
    set_seed(seed)
    dl = DataLoader(DsCls(train_rows, max_len=MAXLEN), batch_size=BATCH, shuffle=True)
    model = ModelCls().to(DEVICE)
    opt = AdamW(model.parameters(), lr=LR)
    total = len(dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, total // 10, total)
    crit = torch.nn.CrossEntropyLoss(weight=WEIGHTS)
    model.train()
    for _ in range(EPOCHS):
        for b in dl:
            opt.zero_grad()
            loss = crit(_fwd(model, b), b["label"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model


def eval_test_f1(model):
    dl = DataLoader(DsCls(load_csv("data/final/test.csv"), max_len=MAXLEN), batch_size=32)
    model.eval(); golds, preds = [], []
    with torch.no_grad():
        for b in dl:
            logits = _fwd(model, b)
            preds += [ID2LABEL[i] for i in logits.argmax(-1).cpu().tolist()]
            golds += [ID2LABEL[i] for i in b["label"].cpu().tolist()]
    return compute_metrics(golds, preds)["macro_f1"]


def main():
    train_rows = load_csv("data/final/train.csv")
    iv = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    for r in iv: r["fact_id"] = int(r["fact_id"])
    KEYS = ["flip_rate", "cue_consistency_error", "context_retention"]

    res = {"baseline": [], "augmented": []}
    for seed in SEEDS:
        rng = random.Random(1000 + seed)
        aug_rows = augment(train_rows, P_AUG, rng)
        for cond, rows in [("baseline", train_rows), ("augmented", aug_rows)]:
            model = train(rows, seed)
            wrap = M._NeuralModel(model, DsCls, TTI, ARCH)
            recs = [{**r, **dict(zip(("pred", "proba"), wrap.predict(r["text"], "overall")))} for r in iv]
            m = MET.compute(recs)
            m["test_macro_f1"] = eval_test_f1(model)
            res[cond].append(m)
            print(f"  seed {seed} {cond:9} flip={m['flip_rate']:.3f} cce={m['cue_consistency_error']:.3f} "
                  f"retain={m['context_retention']:.3f} testF1={m['test_macro_f1']:.3f}", flush=True)
            del model, wrap

    from scipy.stats import wilcoxon
    print(f"\n=== CCA mitigation ({ARCH.upper()}, {len(SEEDS)} seeds, mean +/- std; paired Wilcoxon) ===")
    print(f"{'metric':22}{'baseline':>16}{'augmented':>16}{'paired p':>10}")
    metrics_all = KEYS + ["test_macro_f1"]
    summary = {}
    for k in metrics_all:
        b = [m[k] for m in res["baseline"]]; a = [m[k] for m in res["augmented"]]
        try: p = wilcoxon(b, a).pvalue
        except ValueError: p = float("nan")
        summary[k] = {"baseline_mean": float(np.mean(b)), "baseline_std": float(np.std(b)),
                      "augmented_mean": float(np.mean(a)), "augmented_std": float(np.std(a)), "wilcoxon_p": p}
        print(f"{k:22}{np.mean(b):>8.3f}+/-{np.std(b):.3f}{np.mean(a):>8.3f}+/-{np.std(a):.3f}{p:>10.3f}")
    json.dump({"arch": ARCH, "seeds": SEEDS, "p_aug": P_AUG, "per_seed": res, "summary": summary},
              open(f"outputs/intervention/mitigation_metrics_{ARCH}.json", "w"), indent=2)
    print("\nWant: flip/cce DOWN, retention UP, test_macro_f1 ~maintained.")
    print("Saved outputs/intervention/mitigation_metrics.json")


if __name__ == "__main__":
    main()
