"""Step 4 (Applied Intelligence rigor upgrade): retrain the fine-tuned
models and dump per-item predictions on the 50-fact NATURALISTIC subset
(data/intervention_natural.csv).

intervention/multiseed.py already reports aggregate metrics on this subset
but discards the per-item predictions (same limitation stratified_multiseed.py
fixed for the main 79-fact set). This script fills that specific gap so the
joint (crossed) bootstrap in intervention/joint_uncertainty.py can also cover
the naturalistic subset, not just the main authored set.

Writes to a STAGING directory first, per the plan's "write to a new
directory, verify against known aggregates before promoting" rule:
    outputs/intervention/preds_natural_staging/{arch}_seed{seed}.csv
Promotion to outputs/intervention/preds_natural/ is a separate, manual step
after checking the staged run reproduces intervention/multiseed.py's
already-recorded aggregate flip_rate/CCE/CR for the natural set.

Run from repo root:  python3 intervention/dump_natural_preds.py
"""
import sys, csv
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
from intervention.metrics import compute

SEEDS = [42, 1, 7, 2024, 123]
DEVICE = M.DEVICE
EPOCHS, BATCH, LR, MAXLEN = 5, 16, 2e-5, 128
WEIGHTS = torch.tensor([1.0, 13.7, 17.0], device=DEVICE)
NATURAL_CSV = "data/intervention_natural.csv"

ARCHES = {
    "bert":     (BertABSA, ABSADataset, True),
    "extended": (ExtendedBertABSA, ExtendedABSADataset, True),
    "roberta":  (RobertaABSA, RobertaABSADataset, False),
}

OUT = Path("outputs/intervention/preds_natural_staging")


def set_seed(s):
    import random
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = list(csv.DictReader(open(NATURAL_CSV, encoding="utf-8")))
    print(f"Natural-set rows: {len(all_rows)}")

    for arch, (Mc, Ds, tti) in ARCHES.items():
        for seed in SEEDS:
            path = OUT / f"{arch}_seed{seed}.csv"
            if path.exists():
                print(f"[{arch} seed{seed}] already staged, skipping", flush=True)
                continue
            print(f"[{arch} seed{seed}] training...", flush=True)
            model = train_one(Mc, Ds, tti, seed)
            wrapper = M._NeuralModel(model, Ds, tti, arch)
            recs = []
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["fact_id", "variant", "pred"])
                w.writeheader()
                for r in all_rows:
                    lab, proba = wrapper.predict(r["text"], "overall")
                    w.writerow({"fact_id": r["fact_id"], "variant": r["variant"], "pred": lab})
                    rec = dict(r); rec["pred"] = lab; rec["proba"] = proba
                    recs.append(rec)
            m = compute(recs)
            print(f"  flip_rate={m['flip_rate']:.3f} CCE={m['cue_consistency_error']:.3f} "
                  f"CR={m['context_retention']:.3f} (staged, not yet cross-checked "
                  f"against intervention/multiseed.py's recorded aggregate)", flush=True)
            del model, wrapper

    print(f"\nWrote staged per-item predictions to {OUT}/")
    print("NEXT: compare the printed flip_rate/CCE/CR above against the aggregate "
          "already on record from intervention/multiseed.py for the natural set "
          "(re-run 'python3 intervention/multiseed.py' if that record is missing) "
          "before promoting this staging directory to outputs/intervention/preds_natural/.")


if __name__ == "__main__":
    main()
