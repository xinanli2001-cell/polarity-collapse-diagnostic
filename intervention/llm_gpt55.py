"""Run a newer GPT snapshot (gpt-5.5) over the intervention set, k times.

Why this file exists separately from intervention/llm.py: the gpt-5.5 endpoint
does not accept the parameters the existing wrapper depends on.

  - `logprobs` is rejected outright, so no per-label probability can be read.
    The four behavioural metrics (FR / CCE / CR / BFA) need only the predicted
    label, so they are unaffected; the confidence-shift statistic is simply not
    available for this model and is reported as such.
  - `temperature` cannot be set to 0 (only the default, 1). The run is therefore
    NOT deterministic, unlike the 4o-family snapshots. To avoid presenting a
    single stochastic draw as a fixed measurement, this script repeats the whole
    set REPEATS times and reports mean +/- sd across runs.
  - `max_tokens` is rejected in favour of `max_completion_tokens`, and a budget
    of 1 fails because the model spends tokens on internal reasoning before
    emitting the label, so no output cap is set.

Each repeat is cached separately (cache key includes the repeat index) so a
resumed run never re-bills completed calls.

Run from repo root:
    OPENAI_API_KEY=... python3 intervention/llm_gpt55.py [model_id] [repeats]
"""
from __future__ import annotations
import sys, csv, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from statistics import mean, pstdev

from intervention.stratified_cce import load_items, scores

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-5.5-2026-04-23"
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 3

SYSTEM = ("You are a sentiment classifier for product reviews. "
          "Classify the overall sentiment of the review toward the product. "
          "Consider what the review actually means, including sarcasm. "
          "Answer with exactly one lowercase word: positive, negative, or neutral. "
          "Output only that word, nothing else.")

CACHE_DIR = Path("outputs/llm_cache")
OUT_DIR = Path("outputs/intervention/preds")


def bucket(tok: str):
    t = (tok or "").strip().lower()
    for lab in ("positive", "negative", "neutral"):
        if t.startswith(lab[:3]):
            return lab
    return None


class GPT55:
    """Label-only wrapper. No logprobs, no temperature control (see module docstring)."""

    def __init__(self, model: str, repeat: int):
        from openai import OpenAI
        self._c = OpenAI()
        self.model = model
        self.repeat = repeat
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._path = CACHE_DIR / f"{model}__rep{repeat}.json"
        self._cache = json.load(open(self._path)) if self._path.exists() else {}

    def predict(self, text: str) -> str:
        if text in self._cache:
            return self._cache[text]
        # Long backoff: a transient network drop killed an earlier full run after
        # only ~20s of retries. Cached items are skipped, so a resumed run is cheap,
        # but the loop should ride out a multi-minute outage rather than abort.
        for attempt in range(10):
            try:
                r = self._c.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Review: {text}"}],
                )
                lab = bucket(r.choices[0].message.content) or "neutral"
                break
            except Exception as e:
                if attempt == 9:
                    raise
                wait = min(60, 3 * (2 ** attempt))
                print(f"    retry {attempt+1}/9 in {wait}s ({type(e).__name__})", flush=True)
                time.sleep(wait)
        self._cache[text] = lab
        json.dump(self._cache, open(self._path, "w"))
        return lab


def main():
    rows, ctx, conflicting = load_items()
    all_rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    per_run = []
    for rep in range(REPEATS):
        llm = GPT55(MODEL, rep)
        preds = {}
        p = OUT_DIR / f"llm_{MODEL}_rep{rep}.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["fact_id", "variant", "pred"])
            w.writeheader()
            for i, r in enumerate(all_rows):
                lab = llm.predict(r["text"])
                preds[(r["fact_id"], r["variant"])] = lab
                w.writerow({"fact_id": r["fact_id"], "variant": r["variant"], "pred": lab})
                if i % 100 == 0:
                    print(f"  rep{rep} {i}/{len(all_rows)}", flush=True)

        # flip rate needs the no-cue reference; compute alongside the stratified scores
        flips = [int(preds[(r["fact_id"], r["variant"])] != preds[(r["fact_id"], "none")])
                 for r in all_rows if r["variant"] != "none"]
        polar = {f: c for f, c in ctx.items() if c in ("positive", "negative")}
        bfa_per = {"negative": [], "positive": []}
        for f, c in polar.items():
            bfa_per[c].append(int(preds.get((f, "none")) == c))
        bare_correct = {f for f, c in polar.items() if preds.get((f, "none")) == c}
        pred_of = lambda r: preds.get((r["fact_id"], r["variant"]))
        sa = scores(conflicting, ctx, pred_of)
        sc = scores(conflicting, ctx, pred_of, bare_correct)
        neg_share = sum(1 for r in conflicting if pred_of(r) == "negative") / len(conflicting)

        run = {
            "flip_rate": mean(flips),
            "pooled_cce": sa["pooled_cce"], "macro_cce": sa["macro_cce"],
            "cce_neg_fact": sa["per_polarity"].get("negative", {}).get("cce"),
            "cce_pos_fact": sa["per_polarity"].get("positive", {}).get("cce"),
            "pooled_cr": sa["pooled_cr"], "macro_cr": sa["macro_cr"],
            "cond_macro_cce": sc["macro_cce"],
            "bfa_pooled": mean(bfa_per["negative"] + bfa_per["positive"]),
            "bfa_macro": mean([mean(bfa_per["negative"]), mean(bfa_per["positive"])]),
            "share_negative_on_conflicting": neg_share,
        }
        per_run.append(run)
        print(f"\n--- {MODEL} repeat {rep} ---")
        for k, v in run.items():
            print(f"  {k:30} {v:.3f}")
        print(flush=True)

    keys = list(per_run[0])
    summary = {k: {"mean": mean([r[k] for r in per_run]),
                   "sd": pstdev([r[k] for r in per_run]),
                   "runs": [r[k] for r in per_run]} for k in keys}
    dst = Path(f"outputs/intervention/gpt55_{MODEL}.json")
    json.dump({"model": MODEL, "repeats": REPEATS,
               "note": "temperature not settable (default 1); non-deterministic. "
                       "logprobs unsupported -> no confidence metric.",
               "summary": summary, "per_run": per_run}, open(dst, "w"), indent=2)

    print(f"\n=== {MODEL}, {REPEATS} independent runs (mean +/- sd) ===")
    for k in keys:
        print(f"  {k:30} {summary[k]['mean']:.3f} +/- {summary[k]['sd']:.3f}")
    print("\nReference points:")
    print("  constant-negative on conflicting items: pooled CCE 0.308, pooled CR 0.692, macro CCE 0.500")
    print("  GPT-4o / 4o-mini measured:              pooled CCE 0.288/0.308, macro CCE 0.469/0.500,")
    print("                                          share negative on conflicting 0.98/1.00")
    print(f"Saved {dst}")
    print("=== GPT55 DONE ===")


if __name__ == "__main__":
    main()
