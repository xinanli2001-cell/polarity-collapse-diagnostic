"""Run one seeded model at a time on all local endpoints. Resume at the first unfinished model."""

import csv
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[3] / "sarcasm-cue-reliance/data"
PROBES = OUT.parent / "supp_probes"
CONFIG = json.loads((PROBES / "control_augmentation_config.json").read_text())
SEEDS = CONFIG["seeds_10"]
sys.path.insert(0, str(OUT / "verified_source"))
from src.data.dataset import ABSADataset, ID2LABEL, load_csv
from src.data.extended_dataset import ExtendedABSADataset
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.extended_bert import ExtendedBertABSA
from src.models.robertaabsa import RobertaABSA

ARCH = {
    "bert": (BertABSA, ABSADataset),
    "extended": (ExtendedBertABSA, ExtendedABSADataset),
    "roberta": (RobertaABSA, RobertaABSADataset),
}
DEVICE = "mps"


def log(message):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), message, flush=True)


def augment(rows, seed, words):
    # Both vocabularies have six entries. Identical draws pair the row mask and word index.
    rng = random.Random(1000 + seed)
    result = []
    for row in rows:
        item = row.copy()
        if rng.random() < CONFIG["p_aug"]:
            item["review"] = rng.choice(words) + ", " + row["review"]
        result.append(item)
    return result


def forward(model, batch, arch):
    names = ["input_ids", "attention_mask"]
    if arch != "roberta":
        names.append("token_type_ids")
    return model(*(batch[k].to(DEVICE) for k in names))


def train(arch, seed, rows):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    model_cls, dataset_cls = ARCH[arch]
    loader = DataLoader(dataset_cls(rows, max_len=128), batch_size=16, shuffle=True)
    model = model_cls().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    steps = len(loader) * 5
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 13.7, 17.0], device=DEVICE))
    model.train()
    for epoch in range(5):
        losses = []
        for batch in loader:
            optimizer.zero_grad()
            loss = criterion(forward(model, batch, arch), batch["label"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        avg = torch.stack(losses).mean().item()
        if not np.isfinite(avg):
            raise ValueError("Nonfinite training loss")
        log(f"epoch {epoch + 1}/5 loss={avg:.6f}")
    return model.eval()


@torch.no_grad()
def predict(model, arch, rows, path):
    inputs = [
        dict(
            review=r.get("text", r.get("review")),
            aspect=r.get("aspect", "overall"),
            sentiment="positive",
        )
        for r in rows
    ]
    dataset = ARCH[arch][1](inputs, max_len=128)
    outputs = []
    for batch in DataLoader(dataset, batch_size=32):
        outputs.append(forward(model, batch, arch).softmax(-1).cpu().numpy())
    probs = np.concatenate(outputs)
    if probs.shape != (len(rows), 3) or not np.isfinite(probs).all():
        raise ValueError(f"Bad predictions for {path}")
    identifiers = [
        k for k in ("fact_id", "variant", "item_id", "id", "pair_id", "order") if k in rows[0]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", *identifiers, "pred", "p_positive", "p_negative", "p_neutral"])
        for i, (r, p) in enumerate(zip(rows, probs)):
            w.writerow([i, *[r[k] for k in identifiers], ID2LABEL[int(p.argmax())], *map(float, p)])
    temp.replace(path)


def jobs():
    for arch in ARCH:
        for seed in SEEDS[:5]:
            yield arch, seed, "primary"
    for arch in ("bert", "roberta"):
        for seed in SEEDS:
            for cond in ("baseline", "cca_sentiment", "ctrl_neutral"):
                if cond == "baseline" and seed in SEEDS[:5]:
                    continue
                yield arch, seed, cond


def main():
    assert torch.backends.mps.is_available()
    train_rows = load_csv(DATA / "final/train.csv")
    main_rows = load_csv(DATA / "intervention.csv")
    test = load_csv(DATA / "final/test.csv")
    common = {
        "e4_preds": load_csv(OUT / "e4_natural_semeval_items.csv"),
        "e5_rq2_preds/sarcasm": load_csv(DATA / "filatova_sarcasm.csv"),
        "e5_rq2_preds/mixed": load_csv(DATA / "mixed_sentiment.csv"),
    }
    assert list(map(len, common.values())) == [2470, 418, 144]
    for p in sorted(PROBES.glob("intervention_*.csv")):
        common["e2_preds/" + p.stem.removeprefix("intervention_")] = load_csv(p)
    assert len(common) == 8 and len(test) == 123
    vocab = {"cca_sentiment": CONFIG["seen_cues"], "ctrl_neutral": CONFIG["neutral_prefix_words"]}
    assert len(vocab["cca_sentiment"]) == len(vocab["ctrl_neutral"]) == 6
    done = OUT / "completed"
    done.mkdir(exist_ok=True)
    for number, (arch, seed, cond) in enumerate(jobs(), 1):
        primary = cond == "primary"
        alias = primary and arch != "extended"
        name = f"{arch}_seed{seed}" if primary else f"{arch}_{cond}_seed{seed}"
        baseline = f"{arch}_baseline_seed{seed}"
        marker = done / (name + ".json")
        if marker.exists():
            continue
        started = time.monotonic()
        log(f"START {number}/65 {name}")
        rows = augment(train_rows, seed, vocab[cond]) if cond in vocab else train_rows
        model = train(arch, seed, rows)
        folder = "preds_proba" if primary else "e3_mitigation_preds"
        for d, items in {folder: main_rows, **common}.items():
            path = OUT / d / (name + ".csv")
            predict(model, arch, items, path)
            if alias:
                target = OUT / ("e3_mitigation_preds" if d == folder else d) / (baseline + ".csv")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        if alias or not primary:
            predict(
                model,
                arch,
                test,
                OUT / "e3_mitigation_preds/test" / ((baseline if alias else name) + ".csv"),
            )
        del model
        gc.collect()
        torch.mps.empty_cache()
        seconds = round(time.monotonic() - started, 1)
        info = dict(
            run=name,
            also_used_for=baseline if alias else None,
            seconds=seconds,
            completed=datetime.now().astimezone().isoformat(),
            device=DEVICE,
            torch=torch.__version__,
        )
        marker.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        log(f"DONE {number}/65 {name} {seconds}s")
    log("All local neural predictions exported")


if __name__ == "__main__":
    main()
