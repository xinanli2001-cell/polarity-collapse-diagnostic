"""Run a deterministic, logprob-capable LLM snapshot over the intervention set.

Covers five of the six 2025/2026 additions: GPT-4.1, DeepSeek-V3, DeepSeek-R1,
GPT-5.5 with reasoning turned off, and DeepSeek V4 Flash with thinking turned
off. All five were confirmed (2026-09-01, live API probe) to support both
temperature=0 and logprobs, so -- unlike o3 and full-reasoning GPT-5.5/o1 --
they need only a single deterministic pass, exactly like the original
GPT-4o/4o-mini pipeline (intervention/llm.py). The sixth 2025/2026 addition,
o3, has neither temperature=0 nor logprobs and is run instead via
intervention/llm_gpt55.py (already generic enough to take o3 as MODEL).

Usage (provider picks the base_url + API key env var; extra_body is an
optional raw JSON string appended to the request, e.g. for reasoning_effort
or thinking-mode toggles):

    OPENAI_API_KEY=...   python3 intervention/llm_det2.py gpt-4.1-2025-04-14 openai
    DEEPSEEK_API_KEY=... python3 intervention/llm_det2.py deepseek-chat deepseek
    DEEPSEEK_API_KEY=... python3 intervention/llm_det2.py deepseek-reasoner deepseek
    OPENAI_API_KEY=...   python3 intervention/llm_det2.py gpt-5.5-2026-04-23 openai --extra_body '{"reasoning_effort":"none"}'
    DEEPSEEK_API_KEY=... python3 intervention/llm_det2.py deepseek-v4-flash deepseek --extra_body '{"thinking":{"type":"disabled"}}'

Some of these models spend hidden tokens before the visible label even at
temperature=0 (DeepSeek-R1 always; GPT-5.5/V4-Flash depending on the
effort/thinking setting), so no max_tokens cap is set -- a tight cap
truncates the response to empty content before the label is ever emitted.
"""
from __future__ import annotations
import sys, os, csv, json, math, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from statistics import mean

from intervention.stratified_cce import load_items, scores

LABELS = ["positive", "negative", "neutral"]
SYSTEM = ("You are a sentiment classifier for product reviews. "
          "Classify the overall sentiment of the review toward the product. "
          "Consider what the review actually means, including sarcasm. "
          "Answer with exactly one lowercase word: positive, negative, or neutral. "
          "Output only that word, nothing else.")

CACHE_DIR = Path("outputs/llm_cache")
OUT_DIR = Path("outputs/intervention/preds")

PROVIDER_CFG = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY"},
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY"},
}


def bucket(token: str):
    t = (token or "").strip().lower()
    for lab in LABELS:
        if t.startswith(lab[:3]):
            return lab
    return None


class DetModel:
    def __init__(self, model: str, provider: str, extra_body: dict | None, cache_key: str):
        from openai import OpenAI
        cfg = PROVIDER_CFG[provider]
        key = os.environ.get(cfg["key_env"])
        if not key:
            raise SystemExit(f"{cfg['key_env']} not set")
        self._c = OpenAI(api_key=key, base_url=cfg["base_url"]) if cfg["base_url"] else OpenAI(api_key=key)
        self.model = model
        self.extra_body = extra_body or {}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._path = CACHE_DIR / f"{cache_key}.json"
        self._cache = json.load(open(self._path)) if self._path.exists() else {}

    def _query(self, text: str) -> dict:
        if text in self._cache:
            return self._cache[text]
        for attempt in range(10):
            try:
                kwargs = dict(
                    model=self.model, temperature=0,
                    logprobs=True, top_logprobs=5,  # GPT-5.5 caps at 5; safe for all providers tested
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Review: {text}"}],
                )
                if self.extra_body:
                    kwargs["extra_body"] = self.extra_body
                r = self._c.chat.completions.create(**kwargs)
                break
            except Exception as e:
                if attempt == 9:
                    raise
                wait = min(60, 3 * (2 ** attempt))
                print(f"    retry {attempt+1}/9 in {wait}s ({type(e).__name__}: {e})", flush=True)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("provider", choices=["openai", "deepseek"])
    ap.add_argument("--extra_body", default=None, help="raw JSON string, e.g. reasoning_effort/thinking toggle")
    ap.add_argument("--cache_key", default=None, help="cache filename stem (default: the model id)")
    args = ap.parse_args()
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    cache_key = args.cache_key or args.model

    rows, ctx, conflicting = load_items()
    all_rows = list(csv.DictReader(open("data/intervention.csv", encoding="utf-8")))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    llm = DetModel(args.model, args.provider, extra_body, cache_key)

    preds, probas = {}, {}
    p = OUT_DIR / f"llm_{cache_key}.csv"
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
    dst = Path(f"outputs/intervention/{cache_key}.json")
    json.dump({"model": args.model, "provider": args.provider, "extra_body": extra_body,
               "deterministic": True,
               "note": "temperature=0 and logprobs both supported (verified 2026-09-01); single deterministic pass.",
               "results": res}, open(dst, "w"), indent=2)

    print(f"\n=== {cache_key} (temperature=0, deterministic) ===")
    for k, v in res.items():
        print(f"  {k:32} {v:.3f}")
    print(f"Saved {dst}")
    print("=== DET DONE ===")


if __name__ == "__main__":
    main()
