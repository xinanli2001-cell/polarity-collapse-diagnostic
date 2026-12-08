"""Generate publication-quality vector PDF figures (Fig1.pdf, Fig2.pdf) from unified results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rev_dir = Path(__file__).resolve().parents[1]
    res = json.loads((rev_dir / "analysis/results.json").read_text())
    main_res = res["main"]
    cuda_res = res["cuda"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # ── Figure 1: Pooled vs. Polarity-Macro CCE & CR across all 12 primary systems ──
    systems_fig1 = [
        "VADER",
        "BERT",
        "Aspect-BERT",
        "RoBERTa",
        "GPT-4o",
        "GPT-4o-mini",
        "GPT-4.1",
        "GPT-5.5 (off)",
        "DeepSeek V4 Flash (off)",
        "o3",
        "DeepSeek V4 Flash (default)",
        "GPT-5.5 (default)",
    ]
    short_labels = [
        "VADER",
        "BERT (5s)",
        "Aspect-BERT (5s)",
        "RoBERTa (5s)",
        "GPT-4o",
        "GPT-4o-mini",
        "GPT-4.1",
        "GPT-5.5 (off)",
        "DS-V4-Flash (off)",
        "o3 (3r)",
        "DS-V4-Flash (def.)",
        "GPT-5.5 (def., 3r)",
    ]

    y = np.arange(len(systems_fig1))[::-1]
    h = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.5), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    for ax_idx, (metric_key, title_str, pos_ref, neg_ref) in enumerate([
        ("cce", "(a) Cue-Consistency Error (lower is better)", 0.692, 0.308),
        ("cr", "(b) Context Retention (higher is better)", 0.308, 0.692),
    ]):
        ax = axes[ax_idx]
        pooled_vals = [main_res[s][metric_key]["pooled"] for s in systems_fig1]
        macro_vals = [main_res[s][metric_key]["macro"] for s in systems_fig1]
        ci_low = [macro_vals[i] - main_res[s][metric_key]["ci"][0] for i, s in enumerate(systems_fig1)]
        ci_high = [main_res[s][metric_key]["ci"][1] - macro_vals[i] for i, s in enumerate(systems_fig1)]

        ax.barh(y + h / 2, pooled_vals, height=h, color="#b8c4d0", edgecolor="#5a6b7c",
                linewidth=0.6, label="Pooled (108 neg : 48 pos)" if ax_idx == 0 else None)
        ax.barh(y - h / 2, macro_vals, height=h, color="#2b5c8f" if metric_key == "cr" else "#b23a48",
                edgecolor="#1d2d3d", linewidth=0.6,
                xerr=[ci_low, ci_high], error_kw=dict(lw=0.8, capsize=2, capthick=0.7, ecolor="#222222"),
                label="Polarity-macro CCE [95% CI]" if metric_key == "cce" else "Polarity-macro CR [95% CI]")

        ax.axvline(0.500, color="#222222", linestyle="--", linewidth=0.9,
                   label="Constant pos/neg macro (0.500)" if ax_idx == 0 else None)
        ax.axvline(pos_ref, color="#7a5195", linestyle=":", linewidth=0.85,
                   label="Always-pos pooled (0.692 CCE / 0.308 CR)" if ax_idx == 0 else None)
        ax.axvline(neg_ref, color="#ef5675", linestyle="-.", linewidth=0.85,
                   label="Always-neg pooled (0.308 CCE / 0.692 CR)" if ax_idx == 0 else None)

        ax.set_xlim(-0.02, 1.05)
        ax.set_xlabel(metric_key.upper())
        ax.set_title(title_str, pad=6)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)
        # Group dividers (lexicon | fine-tuned | non-reasoning LLMs | reasoning LLMs)
        for sep_y in [10.5, 7.5, 2.5]:
            ax.axhline(sep_y, color="#888888", linewidth=0.5, linestyle="-", alpha=0.5)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_labels)
    handles = []
    labels = []
    for ax in axes:
        h_i, l_i = ax.get_legend_handles_labels()
        handles.extend(h_i)
        labels.extend(l_i)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.01), ncol=3, frameon=True, fontsize=7.1)

    fig.savefig(rev_dir / "Fig1.pdf", bbox_inches="tight")
    plt.close(fig)

    # ── Figure 2: 3-Way Stratum Outcome Partition (Cue / Neutral / Fact) on Negative vs Positive Facts ──
    rows_fig2 = [
        ("Always negative (ref.)", main_res["Always negative"]),
        ("VADER", main_res["VADER"]),
        ("BERT (main 5s)", main_res["BERT"]),
        ("Aspect-BERT (main 5s)", main_res["Aspect-BERT"]),
        ("RoBERTa (main 5s)", main_res["RoBERTa"]),
        ("GPT-4o", main_res["GPT-4o"]),
        ("GPT-4o-mini", main_res["GPT-4o-mini"]),
        ("GPT-4.1", main_res["GPT-4.1"]),
        ("GPT-5.5 (off)", main_res["GPT-5.5 (off)"]),
        ("DS-V4-Flash (off)", main_res["DeepSeek V4 Flash (off)"]),
        ("o3 (3r)", main_res["o3"]),
        ("DS-V4-Flash (def.)", main_res["DeepSeek V4 Flash (default)"]),
        ("GPT-5.5 (def., 3r)", main_res["GPT-5.5 (default)"]),
        ("BERT base (CUDA 10s)", cuda_res["BERT"]["baseline"]),
        ("BERT + CCA (CUDA 10s)", cuda_res["BERT"]["augmented"]),
        ("RoBERTa base (CUDA 10s)", cuda_res["RoBERTa"]["baseline"]),
        ("RoBERTa + CCA (CUDA 10s)", cuda_res["RoBERTa"]["augmented"]),
    ]

    y2 = np.arange(len(rows_fig2))[::-1]
    fig2, axes2 = plt.subplots(1, 2, figsize=(7.2, 4.8), sharey=True)

    for ax_idx, (pol_key, panel_title) in enumerate([
        ("negative", "(a) Negative Facts + Positive Cues (108 conflicts)"),
        ("positive", "(b) Positive Facts + Negative Cues (48 conflicts)"),
    ]):
        ax = axes2[ax_idx]
        cce_v = np.array([d["cce"][pol_key] for _, d in rows_fig2])
        neu_v = np.array([d["neutral"][pol_key] for _, d in rows_fig2])
        cr_v = np.array([d["cr"][pol_key] for _, d in rows_fig2])

        ax.barh(y2, cce_v, height=0.66, color="#d95f5f", edgecolor="#333333", linewidth=0.45,
                label="Follows cue (CCE)")
        ax.barh(y2, neu_v, left=cce_v, height=0.66, color="#e6c267", edgecolor="#333333", linewidth=0.45,
                label="Predicts neutral")
        ax.barh(y2, cr_v, left=cce_v + neu_v, height=0.66, color="#3b7ea1", edgecolor="#333333", linewidth=0.45,
                label="Retains fact (CR)")

        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Fraction of stratum conflict variants")
        ax.set_title(panel_title, pad=6)
        ax.axvline(0.5, color="#222222", linestyle=":", linewidth=0.7, alpha=0.6)
        for sep_y in [15.5, 14.5, 11.5, 6.5, 3.5]:
            ax.axhline(sep_y, color="#666666", linewidth=0.55, linestyle="--", alpha=0.55)

    axes2[0].set_yticks(y2)
    axes2[0].set_yticklabels([lbl for lbl, _ in rows_fig2])
    axes2[1].legend(loc="upper center", bbox_to_anchor=(-0.06, -0.11), ncol=3, frameon=True)

    fig2.tight_layout()
    fig2.savefig(rev_dir / "Fig2.pdf", bbox_inches="tight")
    plt.close(fig2)
    print("Saved Fig1.pdf and Fig2.pdf")


if __name__ == "__main__":
    main()
