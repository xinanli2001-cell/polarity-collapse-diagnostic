"""Step 4 (Applied Intelligence rigor upgrade): retrain the mitigation
experiment's baseline/augmented pairs and dump per-item predictions.

intervention/mitigation_stratified.py already reports the paired aggregate
metrics (pooled/macro/conditional CCE, macro CR, test macro-F1, Wilcoxon p)
per seed but discards each seed's per-item predictions. This script fills
that gap so the joint (crossed) bootstrap in intervention/joint_uncertainty.py
can be run on the mitigation experiment too, and so that the mitigation
experiment's condition-pairing (baseline vs augmented, SAME seed) is
preserved at the item level -- required by the plan's Step 5 method, which
explicitly keeps the seed pairing intact rather than resampling baseline and
augmented independently.

Writes to a STAGING directory first (see dump_natural_preds.py for the same
convention):
    outputs/intervention/mitigation_preds_staging/{arch}_{condition}_seed{seed}.csv
    columns: fact_id, variant, pred
Promotion to outputs/intervention/mitigation_preds/ is a separate, manual
step after checking the staged run reproduces
outputs/intervention/mitigation_stratified_{arch}.json's already-recorded
per-seed aggregates.

Run from repo root:
    python3 intervention/dump_mitigation_preds.py bert
    python3 intervention/dump_mitigation_preds.py roberta
"""
import sys, csv, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import ABSADataset, load_csv
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.robertaabsa import RobertaABSA
from intervention import models as M

ARCH = sys.argv[1] if len(sys.argv) > 1 else "bert"
ARCHES = {"bert": (BertABSA, ABSADataset, True),
          "roberta": (RobertaABSA, RobertaABSADataset, False)}
ModelCls, DsCls, TTI = ARCHES[ARCH]

SEEDS = [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]
DEVICE = M.DEVICE
EPOCHS, BATCH, LR, MAXLEN, P_AUG = 5, 16, 2e-5, 128, 0.5
WEIGHTS = torch.tensor([1.0, 13.7, 17.0], device=DEVICE)
CUE_WORDS = ["Great", "Amazing", "Perfect", "Terrible", "Awful", "Horrible"]

OUT = Path("outputs/intervention/mitigation_preds_staging")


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = load_csv("data/final/train.csv")
    all_rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    print(f"{ARCH}: {len(SEEDS)} seeds x 2 conditions = {2 * len(SEEDS)} training runs")

    for seed in SEEDS:
        rng = random.Random(1000 + seed)
        aug_rows = augment(train_rows, P_AUG, rng)
        for cond, rows in [("baseline", train_rows), ("augmented", aug_rows)]:
            path = OUT / f"{ARCH}_{cond}_seed{seed}.csv"
            if path.exists():
                print(f"[{ARCH} {cond} seed{seed}] already staged, skipping", flush=True)
                continue
            print(f"[{ARCH} {cond} seed{seed}] training...", flush=True)
            model = train(rows, seed)
            wrap = M._NeuralModel(model, DsCls, TTI, ARCH)
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["fact_id", "variant", "pred"])
                w.writeheader()
                for r in all_rows:
                    lab, _ = wrap.predict(r["text"], "overall")
                    w.writerow({"fact_id": r["fact_id"], "variant": r["variant"], "pred": lab})
            del model, wrap

    print(f"\nWrote staged per-item predictions to {OUT}/")
    print(f"NEXT: recompute pooled/macro CCE per seed from these files and compare "
          f"against outputs/intervention/mitigation_stratified_{ARCH}.json's recorded "
          f"per-seed aggregates before promoting to "
          f"outputs/intervention/mitigation_preds/.")


if __name__ == "__main__":
    main()
