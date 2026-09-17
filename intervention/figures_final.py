"""Final publication figures (vector PDF), using the authoritative Table-1 numbers
so figures and tables are consistent. Run from repo root: python3 intervention/figures_final.py
Outputs docs/figures/fig{1,2,3}_*.pdf (and .png)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["VADER", "BERT", "Extended", "RoBERTa", "GPT-4o", "GPT-4o-mini"]
COL = ["#9aa0a6", "#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]
# Authoritative Table-1 values. Fine-tuned models are mean +/- SD over five
# training seeds. Deterministic systems are shown as point estimates.
flip   = [0.873, 0.435, 0.455, 0.617, 0.357, 0.392]
flip_s = [0.0,   0.094, 0.123, 0.086, 0.0,   0.0]
cce    = [0.981, 0.568, 0.514, 0.555, 0.282, 0.308]
cce_s  = [0.0,   0.099, 0.127, 0.080, 0.0,   0.0]
reten  = [0.019, 0.138, 0.122, 0.191, 0.718, 0.692]

def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf"); fig.savefig(OUT / f"{stem}.png", dpi=150)

# ---- Fig 1: flip rate + CCE across models ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, vals, err, title in [(ax[0], flip, flip_s, "Flip rate (lower is less sensitive)"),
                            (ax[1], cce, cce_s, "Cue-consistency error (lower is better)")]:
    a.bar(range(6), vals, color=COL, yerr=err, capsize=4, alpha=.9)
    a.set_xticks(range(6)); a.set_xticklabels(MODELS, rotation=18, ha="right", fontsize=10)
    a.tick_params(axis="y", labelsize=10)
    a.set_ylim(0, 1.08); a.set_title(title, fontsize=12)
    for x, v in enumerate(vals): a.text(x, v+0.025, f"{v:.2f}", ha="center", fontsize=9)
fig.suptitle("Lexical-cue sensitivity across tested systems", fontsize=13)
fig.tight_layout(); save(fig, "fig1_reliance_ordering")

# ---- Fig 2: retention vs flip scatter ----
fig2, a = plt.subplots(figsize=(5.8, 4.6))
for i, m in enumerate(MODELS):
    a.scatter(flip[i], reten[i], s=180, color=COL[i], edgecolor="k", zorder=3)
    offset = (7, 8 if m != "GPT-4o-mini" else -13)
    a.annotate(m, (flip[i], reten[i]), textcoords="offset points", xytext=offset, fontsize=10)
a.set_xlabel("Flip rate (lower is less sensitive)", fontsize=11)
a.set_ylabel("Context retention (higher preserves fact label)", fontsize=11)
a.set_title("Cue sensitivity and fact-label retention", fontsize=12); a.grid(alpha=.3)
a.set_xlim(0, 1); a.set_ylim(-0.03, 0.85)
fig2.tight_layout(); save(fig2, "fig2_retention_vs_flip")

# ---- Fig 3: per-domain flip rate ----
domains = ["Electronics", "Restaurant", "General"]
by = {"BERT": [0.440, 0.410, 0.455], "Extended-BERT": [0.491, 0.436, 0.426],
      "RoBERTa": [0.554, 0.651, 0.670]}
sig = {"BERT": [0.086, 0.102, 0.112], "Extended-BERT": [0.142, 0.121, 0.140],
       "RoBERTa": [0.105, 0.084, 0.096]}
c3 = {"BERT": "#4c78a8", "Extended-BERT": "#f58518", "RoBERTa": "#54a24b"}
fig3, a = plt.subplots(figsize=(7.5, 4.4)); x = np.arange(3); w = 0.25
for i, (k, v) in enumerate(by.items()):
    a.bar(x + (i-1)*w, v, w, yerr=sig[k], capsize=4, label=k, color=c3[k], alpha=.9)
a.set_xticks(x); a.set_xticklabels(domains, fontsize=11)
a.set_ylabel("Flip rate (mean +/- SD, five seeds)", fontsize=11)
a.set_title("Flip rates by probe domain", fontsize=12); a.set_ylim(0, 0.85)
a.tick_params(axis="y", labelsize=10)
a.legend(fontsize=10); a.grid(axis="y", alpha=.3)
fig3.tight_layout(); save(fig3, "fig3_flip_by_domain")
print("Saved fig1/2/3 as .pdf and .png in", OUT)
