"""Per-domain flip-rate figure (Gate A: the effect reproduces across domains).
Reads outputs/intervention/multiseed_metrics.json. Run from repo root."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/intervention")
d = json.load(open(OUT / "multiseed_metrics.json"))
domains = d["domains"]
archs = ["bert", "extended", "roberta"]
NICE = {"bert": "BERT", "extended": "Extended-BERT", "roberta": "RoBERTa"}
COL = {"bert": "#4c78a8", "extended": "#f58518", "roberta": "#54a24b"}

fig, ax = plt.subplots(figsize=(7.5, 4.4))
x = np.arange(len(domains))
w = 0.25
for i, a in enumerate(archs):
    means = [d["aggregate_by_domain"][dom][a]["flip_rate"]["mean"] for dom in domains]
    stds = [d["aggregate_by_domain"][dom][a]["flip_rate"]["std"] for dom in domains]
    ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=4, label=NICE[a], color=COL[a], alpha=.9)
ax.set_xticks(x); ax.set_xticklabels([dom.capitalize() for dom in domains])
ax.set_ylabel("Flip Rate (mean ± σ, 5 seeds)")
ax.set_title("Lexical-cue flip rate reproduces across domains (Gate A)")
ax.set_ylim(0, 0.85); ax.legend(); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "fig3_flip_by_domain.png", dpi=150)
print("Saved", OUT / "fig3_flip_by_domain.png")
