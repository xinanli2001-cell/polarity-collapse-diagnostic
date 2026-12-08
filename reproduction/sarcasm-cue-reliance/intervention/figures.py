"""Figures for the intervention study. Reads outputs/intervention/{metrics_summary,stats_summary}.json.
Run from repo root: python3 intervention/figures.py"""
import sys, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("outputs/intervention")
metrics = json.load(open(OUT/"metrics_summary.json"))
stats = json.load(open(OUT/"stats_summary.json"))
MODELS = [m for m in ["baseline","bert","extended","roberta"] if m in metrics]
NICE = {"baseline":"VADER","bert":"BERT","extended":"Extended-BERT","roberta":"RoBERTa"}
COL = {"baseline":"#9aa0a6","bert":"#4c78a8","extended":"#f58518","roberta":"#54a24b"}

# ---- Fig 1: lexical-cue reliance ordering (flip_rate + CCE with bootstrap CIs) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, key, title in [(axes[0],"flip_rate","Flip Rate  (lower = more robust)"),
                       (axes[1],"cue_consistency_error","Cue-Consistency Error  (lower = better)")]:
    xs = range(len(MODELS))
    pts = [stats["point"][m][key] for m in MODELS]
    los = [stats["point"][m][key]-stats["ci"][m][key][0] for m in MODELS]
    his = [stats["ci"][m][key][1]-stats["point"][m][key] for m in MODELS]
    ax.bar(xs, pts, color=[COL[m] for m in MODELS], yerr=[los,his], capsize=5, alpha=.9)
    ax.set_xticks(list(xs)); ax.set_xticklabels([NICE[m] for m in MODELS], rotation=15)
    ax.set_ylim(0, 1.05); ax.set_title(title, fontsize=11)
    ax.axhline(0, color="k", lw=.5)
    for x, p in zip(xs, pts):
        ax.text(x, p+0.02, f"{p:.2f}", ha="center", fontsize=9)
fig.suptitle("Lexical-cue reliance across models (28 facts, 95% bootstrap CI)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT/"fig1_reliance_ordering.png", dpi=150)

# ---- Fig 2: context_retention vs flip_rate scatter (the trade-off) ----
fig2, ax = plt.subplots(figsize=(5.6, 4.6))
for m in MODELS:
    ax.scatter(metrics[m]["flip_rate"], metrics[m]["context_retention"],
               s=180, color=COL[m], edgecolor="k", zorder=3, label=NICE[m])
    ax.annotate(NICE[m], (metrics[m]["flip_rate"], metrics[m]["context_retention"]),
                textcoords="offset points", xytext=(8,6), fontsize=9)
ax.set_xlabel("Flip Rate  (cue reliance →)")
ax.set_ylabel("Context Retention  (holds the fact →)")
ax.set_title("More context-driven models sit top-left")
ax.grid(alpha=.3); ax.set_xlim(-0.05,1); ax.set_ylim(-0.05,1)
fig2.tight_layout(); fig2.savefig(OUT/"fig2_retention_vs_flip.png", dpi=150)

print("Saved:")
for f in ["fig1_reliance_ordering.png","fig2_retention_vs_flip.png"]:
    print("  ", OUT/f)
