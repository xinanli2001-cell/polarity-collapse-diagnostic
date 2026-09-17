"""Step 2: mixed-sentiment with HUMAN gold as the primary endpoint.

Uses the two annotators' agreed labels (81 items) as gold. Reports each model's
accuracy and macro-F1 with 95% bootstrap CIs over items. The prespecified
post-"but" rule is reported only as an auxiliary rule-adherence number.

Run:  python3 rq2/mixed_human_primary.py   (OPENAI_API_KEY needed for LLM rows)
"""
import sys, csv, json, random, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from intervention import models as M

random.seed(42)
LAB = ["positive", "negative", "neutral"]
# Set ANNOTATION_DIR to a local directory containing the two agreed-label files.
# The absolute workstation path used in the course copy is intentionally not
# retained in the portable archive.
DIR = Path(os.environ.get("ANNOTATION_DIR", "annotation"))


def read(f):
    import openpyxl
    ws = openpyxl.load_workbook(DIR / f).active
    d, txt = {}, {}
    for r in list(ws.iter_rows(values_only=True))[1:]:
        if r[0] is None:
            continue
        d[str(r[0]).strip()] = str(r[2]).strip().lower() if r[2] else ""
        txt[str(r[0]).strip()] = r[1]
    return d, txt


def but_rule(i):
    return "negative" if i.endswith("pos_but_neg") else "positive"


def boot_ci(gy, preds, B=2000):
    n = len(gy)
    accs, f1s = [], []
    idx = list(range(n))
    for _ in range(B):
        s = [random.choice(idx) for _ in idx]
        g = [gy[k] for k in s]; p = [preds[k] for k in s]
        accs.append(accuracy_score(g, p))
        f1s.append(f1_score(g, p, labels=LAB, average="macro", zero_division=0))
    def ci(v): v = sorted(v); return v[int(.025*B)], v[int(.975*B)]
    return ci(accs), ci(f1s)


def main():
    A, _ = read("mixed_annotatorA.xlsx"); B, txt = read("mixed_annotatorB111(1).xlsx")
    gold = {i: A[i] for i in A if i in B and A[i] == B[i] and A[i] in LAB}
    ids = [i for i in gold if i in txt]
    gy = [gold[i] for i in ids]
    print(f"Mixed human gold: {len(ids)} agreed items")
    # auxiliary: but-rule adherence to human gold
    br = sum(but_rule(i) == gold[i] for i in ids) / len(ids)
    print(f"[auxiliary] post-'but' rule matches human gold: {br:.1%}\n")

    rows = [("VADER", M.BaselineModel())]
    import os
    for L, ck in [(M.load_bert, "checkpoints/bert_absa_best.pt"),
                  (M.load_extended, "checkpoints/extended_bert_best.pt"),
                  (M.load_roberta, "checkpoints/roberta_absa_best.pt")]:
        if os.path.exists(ck):
            rows.append((None, L(ck)))
    try:
        from intervention.llm import LLMModel
        for m in ["gpt-4o-2024-11-20", "gpt-4o-mini-2024-07-18"]:
            rows.append((None, LLMModel(m)))
    except Exception as e:
        print("(LLM skipped:", e, ")")

    out = {}
    print(f"{'model':12}{'acc [95% CI]':>26}{'macroF1 [95% CI]':>26}")
    for name, mod in rows:
        nm = name or mod.name
        preds = [mod.predict(txt[i], "overall")[0] for i in ids]
        acc = accuracy_score(gy, preds); f1 = f1_score(gy, preds, labels=LAB, average="macro", zero_division=0)
        (alo, ahi), (flo, fhi) = boot_ci(gy, preds)
        out[nm] = {"acc": acc, "acc_ci": [alo, ahi], "macro_f1": f1, "f1_ci": [flo, fhi], "n": len(ids)}
        print(f"{nm:12}{f'{acc:.3f} [{alo:.3f},{ahi:.3f}]':>26}{f'{f1:.3f} [{flo:.3f},{fhi:.3f}]':>26}")
    out["_but_rule_adherence"] = br; out["_n"] = len(ids)
    Path("outputs/rq2").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("outputs/rq2/mixed_human_primary.json", "w"), indent=2)
    print("\nSaved outputs/rq2/mixed_human_primary.json")


if __name__ == "__main__":
    main()
