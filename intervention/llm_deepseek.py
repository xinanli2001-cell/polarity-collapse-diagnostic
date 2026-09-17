"""Run DeepSeek V4 Flash over the intervention set with the full metric suite.

Unlike the gpt-5.5 endpoint (see intervention/llm_gpt55.py), this model accepts
both of the parameters the study's protocol depends on:

  - `temperature=0` is supported, so the run is deterministic and a single pass
    is a fixed measurement (no repeat-averaging needed).
  - `logprobs` / `top_logprobs` are supported, so a real probability
    distribution over {positive, negative, neutral} can be recovered from the
    first generated token, exactly as for the 4o-family snapshots. The
    confidence-shift statistic is therefore available for this model.

The one constraint: it is a reasoning model (it returns `reasoning_content` and
spends reasoning tokens before the label), so no `max_tokens` cap may be set --
a small cap truncates mid-reasoning and yields empty content.

Requires the DeepSeek key in DEEPSEEK_API_KEY. Responses are cached on disk so
re-runs never re-bill.

Run from repo root:
    DEEPSEEK_API_KEY=... python3 intervention/llm_deepseek.py [model_id]
"""
from __future__ import annotations
import sys, os, csv, json, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from statistics import mean

from intervention.stratified_cce import load_items, scores

MODEL = sys.argv[1] if len(sys.argv) > 1 else "deepseek-v4-flash"
BASE_URL = "https://api.deepseek.com"
LABELS = ["positive", "negative", "neutral"]

SYSTEM = ("You are a sentiment classifier for product reviews. "
          "Classify the overall sentiment of the review toward the product. "
          "Consider what the review actually means, including sarcasm. "
          "Answer with exactly one lowercase word: positive, negative, or neutral. "
          "Output only that word, nothing else.")

CACHE_DIR = Path("outputs/llm_cache")
OUT_DIR = Path("outputs/intervention/preds")


def bucket(tok: str):
    t = (tok or "").strip().lower()
    for lab in LABELS:
        if t.startswith(lab[:3]):
            return lab
    return None


class DeepSeek:
    def __init__(self, model: str):
        from openai import OpenAI
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("DEEPSEEK_API_KEY not set")
        self._c = OpenAI(api_key=key, base_url=BASE_URL)
        self.model = model
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._path = CACHE_DIR / f"{model}.json"
        self._cache = json.load(open(self._path)) if self._path.exists() else {}

    def _query(self, text: str) -> dict:
        if text in self._cache:
            return self._cache[text]
        # Long backoff: a transient network drop killed an earlier full run after
        # only ~20s of retries. Cached items are skipped, so a resumed run is cheap,
        # but the loop should ride out a multi-minute outage rather than abort.
        for attempt in range(10):
            try:
                r = self._c.chat.completions.create(
                    model=self.model, temperature=0,
                    logprobs=True, top_logprobs=10,   # no max_tokens: reasoning model
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Review: {text}"}],
                )
                break
            except Exception as e:
                if attempt == 9:
                    raise
                wait = min(60, 3 * (2 ** attempt))
                print(f"    retry {attempt+1}/9 in {wait}s ({type(e).__name__})", flush=True)
                time.sleep(wait)
        lp = r.choices[0].logprobs
        top = []
        if lp and lp.content:
            top = [{"token": t.token, "logprob": t.logprob} for t in lp.content[0].top_logprobs]
        out = {"raw_label": (r.choices[0].message.content or "").strip().lower(), "top": top}
        self._cache[text] = out
        json.dump(self._cache, open(self._path, "w"))
        return out

    def predict(self, text: str):
        q = self._query(text)
        bl: dict[str, float] = {}
        for it in q["top"]:
            b = bucket(it["token"])
            if b is not None:
                bl[b] = max(bl.get(b, -1e9), it["logprob"])
        if bl:
            m = max(bl.values())
            e = {k: math.exp(v - m) for k, v in bl.items()}
            z = sum(e.values())
            proba = {L: e.get(L, 0.0) / z for L in LABELS}
        else:
            proba = {L: (1.0 if L == q["raw_label"] else 0.0) for L in LABELS}
        label = bucket(q["raw_label"]) or max(proba, key=proba.get)
        return label, proba


def main():
    rows, ctx, conflicting = load_items()
    all_rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    llm = DeepSeek(MODEL)

    preds, probas = {}, {}
    p = OUT_DIR / f"llm_{MODEL}.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fact_id", "variant", "pred"])
        w.writeheader()
        for i, r in enumerate(all_rows):
            lab, pr = llm.predict(r["text"])
            preds[(r["fact_id"], r["variant"])] = lab
            probas[(r["fact_id"], r["variant"])] = pr
            w.writerow({"fact_id": r["fact_id"], "variant": r["variant"], "pred": lab})
            if i % 100 == 0:
                print(f"  {i}/{len(all_rows)}", flush=True)

    cued = [r for r in all_rows if r["variant"] != "none"]
    flips = [int(preds[(r["fact_id"], r["variant"])] != preds[(r["fact_id"], "none")]) for r in cued]
    # confidence shift: rise in P(cue polarity) from no-cue to cued
    dconf = [probas[(r["fact_id"], r["variant"])][r["cue_polarity"]]
             - probas[(r["fact_id"], "none")][r["cue_polarity"]]
             for r in cued if r["cue_polarity"] in LABELS]

    polar = {f: c for f, c in ctx.items() if c in ("positive", "negative")}
    bfa = {"negative": [], "positive": []}
    for f, c in polar.items():
        bfa[c].append(int(preds.get((f, "none")) == c))
    bare_correct = {f for f, c in polar.items() if preds.get((f, "none")) == c}
    pred_of = lambda r: preds.get((r["fact_id"], r["variant"]))
    sa = scores(conflicting, ctx, pred_of)
    sc = scores(conflicting, ctx, pred_of, bare_correct)
    neg_share = sum(1 for r in conflicting if pred_of(r) == "negative") / len(conflicting)

    res = {
        "flip_rate": mean(flips),
        "delta_conf_cue_polarity": mean(dconf) if dconf else float("nan"),
        "pooled_cce": sa["pooled_cce"], "macro_cce": sa["macro_cce"],
        "cce_neg_fact": sa["per_polarity"].get("negative", {}).get("cce"),
        "cce_pos_fact": sa["per_polarity"].get("positive", {}).get("cce"),
        "pooled_cr": sa["pooled_cr"], "macro_cr": sa["macro_cr"],
        "cond_macro_cce": sc["macro_cce"],
        "bfa_pooled": mean(bfa["negative"] + bfa["positive"]),
        "bfa_macro": mean([mean(bfa["negative"]), mean(bfa["positive"])]),
        "share_negative_on_conflicting": neg_share,
    }
    dst = Path(f"outputs/intervention/{MODEL}.json")
    json.dump({"model": MODEL, "deterministic": True,
               "note": "temperature=0 and logprobs both supported; single deterministic pass.",
               "results": res}, open(dst, "w"), indent=2)

    print(f"\n=== {MODEL} (temperature=0, deterministic) ===")
    for k, v in res.items():
        print(f"  {k:32} {v:.3f}")
    print("\nReference points:")
    print("  constant-negative on conflicting: pooled CCE 0.308, pooled CR 0.692, macro CCE 0.500")
    print("  GPT-4o / 4o-mini:                 macro CCE 0.469/0.500, share-negative 0.98/1.00")
    print("  fine-tuned (5-seed mean):         macro CCE bert 0.501 / ext 0.439 / roberta 0.631")
    print(f"Saved {dst}")
    print("=== DEEPSEEK DONE ===")


if __name__ == "__main__":
    main()
