"""Re-check the CCA mitigation under polarity-stratified (macro) CCE.

intervention/mitigation.py evaluates the mitigation on POOLED cue-consistency
error. Pooled CCE is confounded by the conflicting set's polarity composition
(108 negative-fact/positive-cue vs 48 positive-fact/negative-cue): a constant
"positive" predictor scores pooled CCE 0.692 while following no cue at all.
A drop in pooled CCE after augmentation could therefore reflect a shift in the
model's class prior rather than reduced cue reliance.

This script reruns the same paired baseline-vs-augmented design with identical
seeds and hyperparameters, and reports the mitigation effect on:
  - pooled CCE      (as before, for comparability)
  - macro CCE       (averaged over fact polarity; any constant predictor = 0.500)
  - conditional macro CCE (restricted to facts the model labels correctly bare)
  - macro CR, and in-domain test macro-F1

If the mitigation effect survives on macro CCE, the "reduces cue reliance"
reading holds. If it only appears on pooled CCE, the effect is a class-prior
shift and must be reported as such.

Run from repo root:
    python3 intervention/mitigation_stratified.py bert
    python3 intervention/mitigation_stratified.py roberta
"""
import sys, csv, json, math, os, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from scipy.stats import wilcoxon

from src.data.dataset import ABSADataset, ID2LABEL, load_csv
from src.data.roberta_dataset import RobertaABSADataset
from src.models.bert_absa import BertABSA
from src.models.robertaabsa import RobertaABSA
from src.evaluation.metrics import compute_metrics
from intervention import models as M
from intervention.stratified_cce import load_items, scores

REPO = Path(os.environ.get(
    "R16_REPO_OVERRIDE", Path(__file__).resolve().parents[1])).resolve()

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
    dl = DataLoader(DsCls(load_csv(REPO / "data/final/test.csv"), max_len=MAXLEN), batch_size=32)
    model.eval(); golds, preds = [], []
    with torch.no_grad():
        for b in dl:
            logits = _fwd(model, b)
            preds += [ID2LABEL[i] for i in logits.argmax(-1).cpu().tolist()]
            golds += [ID2LABEL[i] for i in b["label"].cpu().tolist()]
    return compute_metrics(golds, preds)["macro_f1"]


def measure(wrap, all_rows, ctx, conflicting):
    preds = {}
    for r in all_rows:
        lab, _ = wrap.predict(r["text"], "overall")
        preds[(r["fact_id"], r["variant"])] = lab
    bare_correct = {fid for fid, c in ctx.items()
                    if c in ("positive", "negative") and preds.get((fid, "none")) == c}
    pred_of = lambda r: preds.get((r["fact_id"], r["variant"]))
    s_all = scores(conflicting, ctx, pred_of)
    s_cond = scores(conflicting, ctx, pred_of, bare_correct)
    return {"pooled_cce": s_all["pooled_cce"], "macro_cce": s_all["macro_cce"],
            "pooled_cr": s_all["pooled_cr"], "macro_cr": s_all["macro_cr"],
            "cond_macro_cce": s_cond["macro_cce"],
            "cce_neg": s_all["per_polarity"].get("negative", {}).get("cce", float("nan")),
            "cce_pos": s_all["per_polarity"].get("positive", {}).get("cce", float("nan")),
            "n_bare_correct": len(bare_correct)}


def summarize_paired(metric, baseline, augmented):
    """Summarize a declared paired endpoint without deleting missing cells.

    A paired test over ten declared seeds is not the same analysis after either
    condition loses an observation.  In particular, a missing polarity stratum
    makes conditional macro-CCE undefined.  Report that endpoint as not
    assessable and identify every affected seed/condition; never substitute a
    one-stratum mean or a post-hoc complete-case test.
    """
    if len(baseline) != len(SEEDS) or len(augmented) != len(SEEDS):
        raise ValueError(
            f"{metric}: expected {len(SEEDS)} paired values per condition, "
            f"found {len(baseline)} and {len(augmented)}")
    invalid = []
    for seed, b, a in zip(SEEDS, baseline, augmented):
        if not math.isfinite(float(b)) or not math.isfinite(float(a)):
            invalid.append({
                "seed": seed,
                "baseline": "finite" if math.isfinite(float(b)) else "undefined",
                "augmented": "finite" if math.isfinite(float(a)) else "undefined",
            })
    if invalid:
        return {
            "status": "NOT_ASSESSABLE",
            "reason": "one or more declared paired cells are undefined",
            "n_expected_pairs": len(SEEDS),
            "n_valid_pairs": len(SEEDS) - len(invalid),
            "invalid_pairs": invalid,
            "baseline_mean": None,
            "baseline_std": None,
            "augmented_mean": None,
            "augmented_std": None,
            "wilcoxon_p": None,
        }
    p = float(wilcoxon(baseline, augmented).pvalue)
    return {
        "status": "ASSESSED",
        "reason": None,
        "n_expected_pairs": len(SEEDS),
        "n_valid_pairs": len(SEEDS),
        "invalid_pairs": [],
        "baseline_mean": float(np.mean(baseline)),
        "baseline_std": float(np.std(baseline)),
        "augmented_mean": float(np.mean(augmented)),
        "augmented_std": float(np.std(augmented)),
        "wilcoxon_p": p,
    }


def json_safe(value):
    """Convert non-finite legacy metric cells to JSON null."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return value


def main():
    train_rows = load_csv(REPO / "data/final/train.csv")
    with (REPO / "data/intervention.csv").open(encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    _, ctx, conflicting = load_items()

    res = {"baseline": [], "augmented": []}
    for seed in SEEDS:
        rng = random.Random(1000 + seed)
        aug_rows = augment(train_rows, P_AUG, rng)
        for cond, rows in [("baseline", train_rows), ("augmented", aug_rows)]:
            model = train(rows, seed)
            wrap = M._NeuralModel(model, DsCls, TTI, ARCH)
            m = measure(wrap, all_rows, ctx, conflicting)
            m["test_macro_f1"] = eval_test_f1(model)
            res[cond].append(m)
            print(f"  seed {seed} {cond:9} pooled={m['pooled_cce']:.3f} "
                  f"macro={m['macro_cce']:.3f} cond={m['cond_macro_cce']:.3f} "
                  f"F1={m['test_macro_f1']:.3f}", flush=True)
            del model, wrap

    KEYS = ["pooled_cce", "macro_cce", "cond_macro_cce", "pooled_cr", "macro_cr",
            "cce_neg", "cce_pos", "test_macro_f1"]
    print(f"\n=== CCA mitigation, stratified ({ARCH.upper()}, {len(SEEDS)} seeds) ===")
    print(f"{'metric':18}{'baseline':>17}{'augmented':>17}{'paired p':>10}")
    summary = {}
    for k in KEYS:
        b = [m[k] for m in res["baseline"]]; a = [m[k] for m in res["augmented"]]
        row = summarize_paired(k, b, a)
        summary[k] = row
        if row["status"] == "ASSESSED":
            print(f"{k:18}{row['baseline_mean']:>9.3f}+/-{row['baseline_std']:.3f}"
                  f"{row['augmented_mean']:>9.3f}+/-{row['augmented_std']:.3f}"
                  f"{row['wilcoxon_p']:>10.3f}")
        else:
            bad = ", ".join(
                f"seed {x['seed']} (baseline={x['baseline']}, augmented={x['augmented']})"
                for x in row["invalid_pairs"])
            print(f"{k:18}{'NOT_ASSESSABLE':>44}  [{bad}]")

    dst = REPO / f"outputs/intervention/mitigation_stratified_{ARCH}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        json.dump(json_safe({"arch": ARCH, "seeds": SEEDS, "p_aug": P_AUG,
                            "per_seed": res, "summary": summary}),
                  fh, indent=2, allow_nan=False)
    print(f"\nDegenerate always-positive baseline: pooled=0.692 macro=0.500")
    print(f"KEY QUESTION: does the CCE drop survive on macro_cce, or only pooled_cce?")
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
