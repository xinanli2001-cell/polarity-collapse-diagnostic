"""Step 1 of the Applied Intelligence rigor upgrade: freeze the current raw
prediction outputs with a SHA-256 manifest, so every later re-analysis
(joint bootstrap, table verification, retrains) has a fixed baseline to
diff against and reproduce.

Usage: python3 intervention/freeze_manifest.py
Writes: outputs/manifest_frozen_<YYYYMMDD>.json
"""
from __future__ import annotations
import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN_GLOBS = [
    "outputs/intervention/preds/*.csv",
    "outputs/intervention/preds_natural/*.csv",
    "outputs/intervention/mitigation_preds/*.csv",
    "outputs/llm_cache/*.json",
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = []
    for pattern in FROZEN_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            entries.append({
                "path": str(p.relative_to(ROOT)),
                "sha256": sha256_of(p),
                "bytes": p.stat().st_size,
            })

    manifest = {
        "frozen_date": date.today().isoformat(),
        "n_files": len(entries),
        "files": entries,
        "fact_populations": {
            "flip_rate": {
                "n_facts": 79,
                "note": "All 79 facts (electronics/restaurant/general, "
                        "including 27 neutral-context facts) x 6 cues = "
                        "474 cued items. Denominator confirmed from "
                        "intervention/metrics.py:compute() -- iterates "
                        "over every non-'none' variant record, no "
                        "polarity filter.",
            },
            "macro_cce_cr": {
                "n_facts": 52,
                "note": "Polar facts only (C^+- = 36 negative + 16 "
                        "positive), 3 opposite-polarity cues each = 156 "
                        "conflicting items. Confirmed from metrics.py: "
                        "conflict_follow_cue/conflict_keep_ctx only "
                        "append when context_polarity in "
                        "(positive,negative) and cue_polarity != "
                        "context_polarity.",
            },
            "conditional_macro_cce": {
                "n_facts": "varies per seed",
                "note": "Restricted to facts the model already classifies "
                        "correctly on the no-cue variant. This subset is "
                        "NOT fixed across seeds/architectures -- the "
                        "joint bootstrap must recompute which facts "
                        "qualify inside each resample, not reuse a "
                        "precomputed fixed list.",
            },
            "bare_fact_accuracy": {
                "n_facts": 52,
                "note": "Polar facts only, no-cue variant "
                        "(none_context_acc in metrics.py).",
            },
            "deterministic_systems": {
                "systems": ["VADER", "GPT-4o", "GPT-4o-mini", "GPT-4.1",
                            "DeepSeek-V3", "DeepSeek-R1",
                            "DeepSeek-V4-Flash (thinking on/off)",
                            "GPT-5.5 (reasoning off)"],
                "note": "Single deterministic call per item -- only "
                        "fact-level resampling uncertainty applies, no "
                        "seed dimension.",
            },
            "repeat_call_uncertainty": {
                "systems": ["GPT-5.5 (reasoning on, 3 reps)",
                            "o3 (3 reps)"],
                "note": "A THIRD variance source, distinct from "
                        "training-seed variance: repeated non-"
                        "deterministic API calls of the same fixed "
                        "checkpoint. Must be reported separately, not "
                        "pooled with the 5-seed fine-tuned-model "
                        "variance or treated as equivalent to it.",
            },
        },
    }

    out_path = ROOT / f"outputs/manifest_frozen_{manifest['frozen_date'].replace('-', '')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Wrote {out_path} ({manifest['n_files']} files hashed)")


if __name__ == "__main__":
    main()
