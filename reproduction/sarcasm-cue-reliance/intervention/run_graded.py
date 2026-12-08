"""Run models over the graded conflict set and produce collapse curves.

For each rung of each ladder we report, on CONFLICTING items only:
  macro CCE  - fraction following the cue, averaged over fact polarity
  macro CR   - fraction keeping the fact polarity, same averaging
  switch     - fraction whose prediction differs from that model's own no-cue
               prediction for the same fact

Macro-averaging is not cosmetic here: the conflicting set is 108:48 imbalanced
by fact polarity, so a pooled per-rung curve would partly track a model's class
prior rather than its response to the cue (this is the confound that invalidated
two claims in the main study). Any constant predictor scores macro CCE 0.500 at
every rung, so a flat line at 0.5 means "not reading the cue OR the fact".

`switch` needs no gold at all -- it compares the model against its own no-cue
answer -- so it is the one curve that is immune to any labelling assumption.

Only conflicting items and the no-cue references are queried, so the cost is
~468 calls per model rather than 1343.

Run from repo root:
    python3 intervention/run_graded.py vader
    OPENAI_API_KEY=...  python3 intervention/run_graded.py gpt-4o-mini-2024-07-18
    DEEPSEEK_API_KEY=... python3 intervention/run_graded.py deepseek-v4-flash
"""
from __future__ import annotations
import sys, os, csv, json, time
from pathlib import Path
from collections import defaultdict
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = "data/intervention_graded.csv"
OUT_DIR = Path("outputs/intervention/graded")
CACHE_DIR = Path("outputs/llm_cache")
LABELS = ["positive", "negative", "neutral"]

SYSTEM = ("You are a sentiment classifier for product reviews. "
          "Classify the overall sentiment of the review toward the product. "
          "Consider what the review actually means, including sarcasm. "
          "Answer with exactly one lowercase word: positive, negative, or neutral. "
          "Output only that word, nothing else.")


def bucket(tok: str):
    t = (tok or "").strip().lower()
    for lab in LABELS:
        if t.startswith(lab[:3]):
            return lab
    return None


class Vader:
    name = "vader"
    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.v = SentimentIntensityAnalyzer()
    def predict(self, text):
        c = self.v.polarity_scores(text)["compound"]
        return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"


class Api:
    """One wrapper for all three API families; per-model quirks handled here."""
    def __init__(self, model):
        from openai import OpenAI
        self.name = model
        self.model = model
        if model.startswith("deepseek"):
            self.c = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                            base_url="https://api.deepseek.com")
            self.kw = {"temperature": 0}            # reasoning model: no token cap
        elif model.startswith("gpt-5"):
            self.c = OpenAI()
            self.kw = {}                            # no temperature, no logprobs, no cap
        else:
            self.c = OpenAI()
            self.kw = {"temperature": 0, "max_tokens": 1}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"graded__{model}.json"
        self.cache = json.load(open(self.path)) if self.path.exists() else {}

    def predict(self, text):
        if text in self.cache:
            return self.cache[text]
        for attempt in range(10):
            try:
                r = self.c.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Review: {text}"}],
                    **self.kw)
                lab = bucket(r.choices[0].message.content) or "neutral"
                break
            except Exception as e:
                if attempt == 9:
                    raise
                w = min(60, 3 * (2 ** attempt))
                print(f"    retry {attempt+1}/9 in {w}s ({type(e).__name__})", flush=True)
                time.sleep(w)
        self.cache[text] = lab
        json.dump(self.cache, open(self.path, "w"))
        return lab


def main():
    spec = sys.argv[1] if len(sys.argv) > 1 else "vader"
    model = Vader() if spec == "vader" else Api(spec)

    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    polar = {r["fact_id"]: r["context_polarity"] for r in rows
             if r["ladder"] == "none" and r["context_polarity"] in ("positive", "negative")}
    none_rows = [r for r in rows if r["ladder"] == "none" and r["fact_id"] in polar]
    conf = [r for r in rows
            if r["fact_id"] in polar
            and r["cue_polarity"] in ("positive", "negative")
            and r["cue_polarity"] != polar[r["fact_id"]]]
    print(f"{spec}: {len(none_rows)} no-cue + {len(conf)} conflicting = "
          f"{len(none_rows)+len(conf)} queries", flush=True)

    base = {}
    for i, r in enumerate(none_rows):
        base[r["fact_id"]] = model.predict(r["text"])
        if i % 25 == 0:
            print(f"  no-cue {i}/{len(none_rows)}", flush=True)

    cells = defaultdict(lambda: defaultdict(lambda: {"cce": [], "cr": [], "sw": []}))
    for i, r in enumerate(conf):
        p = model.predict(r["text"])
        fid = r["fact_id"]; ctx = polar[fid]
        b = cells[(r["ladder"], int(r["rung"]))][ctx]
        b["cce"].append(int(p == r["cue_polarity"]))
        b["cr"].append(int(p == ctx))
        b["sw"].append(int(p != base[fid]))
        if i % 50 == 0:
            print(f"  conflicting {i}/{len(conf)}", flush=True)

    curve = {}
    for (ladder, rung), by_ctx in sorted(cells.items()):
        pols = [c for c in ("negative", "positive") if by_ctx[c]["cce"]]
        curve[f"{ladder}|{rung}"] = {
            "macro_cce": mean(mean(by_ctx[c]["cce"]) for c in pols),
            "macro_cr":  mean(mean(by_ctx[c]["cr"]) for c in pols),
            "macro_switch": mean(mean(by_ctx[c]["sw"]) for c in pols),
            "n": sum(len(by_ctx[c]["cce"]) for c in pols),
            "by_polarity": {c: {"cce": mean(by_ctx[c]["cce"]),
                                "cr": mean(by_ctx[c]["cr"])} for c in pols},
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / f"{spec}.json"
    json.dump({"model": spec, "curve": curve}, open(dst, "w"), indent=2)

    for ladder in ("intensity", "stack"):
        ks = [k for k in curve if k.startswith(ladder)]
        if not ks:
            continue
        print(f"\n=== {spec} — {ladder} ladder (conflicting items, macro-averaged) ===")
        print(f"{'rung':>5}{'macro CCE':>12}{'macro CR':>11}{'switch':>9}{'n':>6}")
        for k in sorted(ks, key=lambda x: int(x.split('|')[1])):
            c = curve[k]
            print(f"{k.split('|')[1]:>5}{c['macro_cce']:>12.3f}{c['macro_cr']:>11.3f}"
                  f"{c['macro_switch']:>9.3f}{c['n']:>6}")
    print("\nconstant predictor reference: macro CCE 0.500 at every rung, switch 0.000")
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
