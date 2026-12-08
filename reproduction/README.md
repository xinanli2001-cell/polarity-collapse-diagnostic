# Reproduction package for the APIN-D-26-13472 revision (v0.2.0)

This folder accompanies the major revision of *Polarity Collapse under Cue–Fact Conflict: A Human-Validated, Stratified Diagnostic of Sentiment Models* (Applied Intelligence, APIN-D-26-13472). From the archived item-level predictions it regenerates every table and figure in the revised manuscript that rests on data. It does not retrain models or re-query paid APIs.

The folder mirrors the author's local layout, so the analysis scripts run unchanged. Run every command below from this `reproduction/` folder.

## Contents

| Path | Contents |
|---|---|
| `sarcasm-cue-reliance/data/intervention.csv` | Primary probe: 79 author-written factual clauses, 553 inputs |
| `sarcasm-cue-reliance/data/mixed_sentiment.csv` | Author-written two-clause mixed-sentiment set |
| `sarcasm-cue-reliance/data/final/test.csv` | In-domain test split as IDs, aspects and author labels only (review text removed) |
| `sarcasm-cue-reliance/outputs/intervention/preds/` | Item-level predictions on the primary probe: 15 fine-tuned runs, 14 LLM runs |
| `sarcasm-cue-reliance/outputs/llm_cache/` | LLM first-token logprob caches, restricted to the 553 probe texts |
| `sarcasm-cue-reliance/annotation/` | Anonymized validation labels: annotators A/B (two batches), adjudication workbook, item key |
| `manual labeling/` | Anonymized sarcasm and mixed-sentiment labels (Filatova text removed) |
| `sarcasm-cue-reliance/{intervention,src,rq2}/` | Model wrappers, metrics, data builders |
| `outputs/APIN-D-26-13472_revision/analysis/` | Revision analysis scripts, the five supplementary probes, and all outputs |
| `.../analysis/supp_outputs/` | 65 supplementary training runs: 744 item-level prediction CSVs, summary JSONs, `RUN_MANIFEST.json`, training log |
| `archives/cuda_mitigation_preds.zip` | 40 CUDA mitigation runs, item-level predictions |
| `archives/mps_archived_aggregate.zip` | Archived ten-seed MPS mitigation record (seed-level aggregate only) |
| `MANIFEST.sha256` | SHA-256 of every file in this folder |

**Not included:**
- third-party review text (Datafiniti Amazon reviews, the Filatova corpus, SemEval-2014 sentences or XML);
- the 50 review-derived clauses;
- rater identities and consent forms;
- API keys and model weights.

Workbook metadata has been cleared. Prediction tables carry item IDs only.

## Environment

Tested with Python 3.13.9, numpy 2.4.0, scipy 1.17.1, scikit-learn 1.8.0, openpyxl 3.1.5, vaderSentiment 3.3.2, spaCy 3.8.13 with `en_core_web_sm` 3.8.0, and matplotlib 3.10.8. Retraining (not needed here) also used torch 2.9.1 and transformers 5.4.0.

```bash
pip install numpy scipy scikit-learn openpyxl vaderSentiment spacy matplotlib
python -m spacy download en_core_web_sm
```

## Regenerating the results

```bash
A=outputs/APIN-D-26-13472_revision/analysis
O=$A/supp_outputs

python3 $A/reanalyze.py sarcasm-cue-reliance archives/cuda_mitigation_preds.zip
python3 $A/conditional_mitigation.py
python3 $A/mps_effects.py archives/mps_archived_aggregate.zip > $A/mps_effects.json
python3 $A/build_supp_probes.py
python3 $O/probe_summary.py
python3 $O/e4_summary.py
python3 $A/make_figures.py
```

E5 (Tables 11–12) needs the upstream Filatova corpus, which is not redistributed here:

```bash
git clone https://github.com/ef2020/SarcasmAmazonReviewsCorpus filatova
git -C filatova checkout 7d59500a6344
(cd sarcasm-cue-reliance && python3 rq2/build_sarcasm.py)
python3 $O/e5_summary.py
```

The scripts overwrite the shipped outputs in place. In a git checkout, `git status` and `git diff` then show what changed. In the author's clean-copy test, every regenerated file matched the shipped one except for the following:
- `mps_effects.json`: confidence-interval endpoints differ by about 1e-12, from floating-point rounding;
- `e5_rq2_human_ci.json`: the absolute paths under `filtering_audit/source_artifacts` differ, and `alignment/sarcasm/text_mismatch_ids` is empty because the text it checks has been removed.

## Where each table and figure comes from

Table and figure numbers follow the revised manuscript.

| Item | Script | Output |
|---|---|---|
| Table 1 | literature comparison | — |
| Table 2 (agreement) | `reanalyze.py` | `results.json` → `annotation` |
| Table 3 (API configurations) | documentation; prompt in `api_prompt.txt` | — |
| Tables 4–7, 10 | `reanalyze.py` | `results.json` → `main`; `eligible_transitions.csv` |
| Table 8 (Δπ) | VADER and LLM rows: `reanalyze.py`; fine-tuned rows: `probe_summary.py` | `results.json`; `e1_finetuned_delta_pi.json` |
| Table 9 | probe rows: `probe_summary.py`; SemEval rows: `e4_summary.py` | `e2_generalization_summary.json`; `e4_natural_conflict_results.json`, `e4_matched_controls.csv` |
| Tables 11–12 (VADER and fine-tuned rows) | `e5_summary.py` (needs Filatova) | `e5_rq2_human_ci.json` |
| Table 13 (CUDA replication) | `reanalyze.py` | `results.json` → `cuda` |
| Table 14 (neutral-prefix control) | `probe_summary.py` | `e3_control_mitigation.json` |
| Table 15 (conditional endpoint) | `conditional_mitigation.py` | `mitigation_conditional_per_seed.csv`, `mitigation_conditional_summary.csv` |
| Table 16 (in-domain macro-F1) | `mps_effects.py` | `mps_effects.json` |
| Section 9, fresh-pass macro-F1 | `probe_summary.py` | `e3_control_mitigation.json` → `test` |
| Figs. 1–2 | `make_figures.py` | `../Fig1.pdf`, `../Fig2.pdf` |

## What cannot be regenerated from this folder

- **GPT rows of Tables 11–12.** These are retained single-run summaries. The item-level API predictions on the sarcasm and mixed-sentiment sets were not archived.
- **Archived MPS series** (Table 16 and the archived rows of Table 15). Only seed-level aggregates survive, with no item-level predictions or per-polarity eligibility counts. `mps_effects.py` recomputes Table 16 from those aggregates; the archived conditional values in Table 15 are copied from the first submission.
- **Model training.** `supp_outputs/train.py` retrains the 65 supplementary models, but it needs the Datafiniti-derived training split, which must be obtained from the upstream source under its own terms (see `SOURCE_DATA.md` at the repository root).
- **LLM queries.** The paid APIs were not re-queried for the revision. Cached logprobs cover the primary probe only.
- **SemEval item table and E4 VADER predictions.** `supp_outputs/build_natural_conflict_eval.py` and `run_vader_supp.py` rebuild them from the upstream SemEval-2014 files. The shipped `e4_natural_semeval_items_textfree.csv` keeps everything except the sentence text, and adds a word count.
- **Review-derived clause audit** (`review_clauses.json`). It depends on Datafiniti-derived text.

## Annotation data

Five non-author volunteers provided the labels: two A/B pairs plus one adjudicator. Each signed a consent form before starting work. Each workbook identifies items by opaque ID and raters only as A or B. The adjudication workbook shows the two anonymized responses for each disputed dimension; the adjudicator chose one of them for every disputed cell.

## License

No additional license is granted. Third-party datasets remain under their providers' terms. See `LICENSE_STATUS.md` at the repository root.
