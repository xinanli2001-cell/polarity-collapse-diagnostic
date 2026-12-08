"""Zero-shot LLM wrapper for the intervention + sarcasm studies.

Same interface as intervention/models.py: predict(text, aspect) -> (label, proba).

Confidence: reads top_logprobs of the first generated token and builds a real
probability distribution over {positive, negative, neutral} (softmax over the
per-label logprobs), so it is comparable to the neural models' softmax.

Determinism/cost: temperature=0 and an on-disk JSON cache keyed by (model, text)
so re-runs never re-bill. Requires OPENAI_API_KEY in the environment.
"""
from __future__ import annotations
import os, json, math
from pathlib import Path

LABELS = ["positive", "negative", "neutral"]
CACHE_DIR = Path("outputs/llm_cache")

SYSTEM = ("You are a sentiment classifier for product reviews. "
          "Classify the overall sentiment of the review toward the product. "
          "Consider what the review actually means, including sarcasm. "
          "Answer with exactly one lowercase word: positive, negative, or neutral. "
          "Output only that word, nothing else.")


def _bucket(token: str) -> str | None:
    t = token.strip().lower()
    if t.startswith("pos"):
        return "positive"
    if t.startswith("neg"):
        return "negative"
    if t.startswith("neu"):
        return "neutral"
    return None


class LLMModel:
    def __init__(self, model: str = "gpt-4o-2024-11-20"):
        from openai import OpenAI
        self._client = OpenAI()  # reads OPENAI_API_KEY from env
        self.model_id = model
        self.name = "llm:" + model.split("-2024")[0]
        self._cache_path = CACHE_DIR / f"{model}.json"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._cache = json.load(open(self._cache_path)) if self._cache_path.exists() else {}

    def _save(self):
        json.dump(self._cache, open(self._cache_path, "w"))

    def _query(self, text: str) -> dict:
        if text in self._cache:
            return self._cache[text]
        resp = self._client.chat.completions.create(
            model=self.model_id, temperature=0, max_tokens=1,
            logprobs=True, top_logprobs=20,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Review: {text}"}],
        )
        top = resp.choices[0].logprobs.content[0].top_logprobs
        raw_label = resp.choices[0].message.content.strip().lower()
        out = {"raw_label": raw_label,
               "top": [{"token": t.token, "logprob": t.logprob} for t in top]}
        self._cache[text] = out
        self._save()
        return out

    def predict(self, text: str, aspect: str = "overall"):
        q = self._query(text)
        # aggregate first-token logprobs into 3 label buckets (max per bucket)
        bucket_lp: dict[str, float] = {}
        for item in q["top"]:
            b = _bucket(item["token"])
            if b is not None:
                bucket_lp[b] = max(bucket_lp.get(b, -1e9), item["logprob"])
        if bucket_lp:
            m = max(bucket_lp.values())
            exp = {k: math.exp(v - m) for k, v in bucket_lp.items()}
            z = sum(exp.values())
            proba = {L: exp.get(L, 0.0) / z for L in LABELS}
        else:  # fallback: trust the sampled word
            proba = {L: (1.0 if L == q["raw_label"] else 0.0) for L in LABELS}
        label = _bucket(q["raw_label"]) or max(proba, key=proba.get)
        return label, proba
