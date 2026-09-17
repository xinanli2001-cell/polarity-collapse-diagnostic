# Reproducibility

Artifacts and procedures for recomputing the diagnostic-study results
(RQ1/RQ2/RQ3, the polarity-stratified re-analysis, the reasoning-configuration
comparison, and the mitigation experiment). Updated on 2026-09-06 after the
Round 16 statistical and verifier audit: the primary LLM comparison contains eight configurations;
two historical DeepSeek aliases are retained only as version-unverified
archival results. Frozen-label recomputation and regeneration of historical
API responses are different reproducibility claims; the latter is limited
by the missing response provenance described below.

## Environment
- The original study record used macOS on Apple Silicon (MPS); the later backfill used a Colab CUDA T4. The code selects CUDA, MPS, or CPU when available, but cross-backend retraining is a replication comparison rather than an exact reconstruction of the original run.
- Python 3.13; the dependency versions intended for the full project are recorded in `requirements-lock.txt`. The smaller cross-check package uses `requirements-verify.txt` for its verification-only environment.
- Environment setup, a passing unit-test run, claim verification, table comparison, and clean-extraction verification are separate pieces of evidence. This document does not treat success in one as evidence that another has passed; use the generated logs and JSON summaries from the same package build for the current status.

```bash
pip install -r requirements-lock.txt
python -m spacy download en_core_web_sm
```

## Run protocol, seeds, and model provenance
- Fine-tuned models (BERT, aspect-marker BERT, RoBERTa): 5 training seeds `[42, 1, 7, 2024, 123]` for the main study, 10 paired seeds `[42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]` for the mitigation experiment. All headline metrics are reported as mean ± σ over these seeds.
- Rule-based (VADER) baseline: deterministic.
- **Eight primary LLM configurations and two unverified archival configurations**:
  - Five primary non-reasoning configurations have one cached response per intervention item, with `temperature=0` requested and first-token log-probabilities stored: GPT-4o (`gpt-4o-2024-11-20`), GPT-4o-mini (`gpt-4o-mini-2024-07-18`), GPT-4.1 (`gpt-4.1-2025-04-14`), GPT-5.5 (`gpt-5.5-2026-04-23`) with `reasoning_effort='none'`, and DeepSeek V4 Flash (`deepseek-v4-flash`) with `thinking:{type:'disabled'}`. The OpenAI IDs are dated snapshot requests; the DeepSeek ID is an undated service alias. A zero-temperature request and a replayable local cache do not establish API determinism.
  - GPT-5.5 at its default reasoning setting and o3 (`o3-2025-04-16`) each have three separately cached runs of the 553-item intervention set. The scripts omit temperature and reasoning effort and store labels only. Means and population SDs describe those three recorded runs; they do not verify the effective server-side effort or isolate reasoning from decoding differences.
  - DeepSeek V4 Flash at the default thinking setting has one cached response per intervention item. Its script omits an explicit thinking toggle and requests `temperature=0`; the [official thinking-mode documentation](https://api-docs.deepseek.com/guides/thinking_mode/) states that temperature is ignored in thinking mode even when the request is accepted. API repeat-run uncertainty for this configuration was not measured. Its comparison with the disabled configuration also differs in the requested `top_logprobs` count (10 versus 5), and the floating alias does not demonstrate fixed underlying weights across calls.
  - The files historically named `deepseek-v3` and `deepseek-r1` record the requested aliases `deepseek-chat` and `deepseek-reasoner`, respectively, with one cached response per intervention item. Their actual served versions cannot be recovered from the retained records. The [official 2026-04-24 release notice](https://api-docs.deepseek.com/news/news260424/) documents migration of these aliases and a planned 2026-07-24 retirement. They therefore do not substantiate 2025 V3/R1 checkpoints and are excluded from the primary reasoning and year comparisons; their numerical results remain archived under the original filenames.
  - Regenerating any LLM result requires the relevant vendor API key. Responses are cached under `outputs/llm_cache/` (18 files in this inspection: 14 for the main probe and 4 for the graded-cue check); **this cache is not committed**. Cache keys contain review text; redistribution must be assessed against the originating dataset and the licensing tiers below rather than inferred from the cache format.
  - The 14 caches for the main 553-item probe store only `raw_label`/`top` objects or label strings. They lack returned model/version identifiers, request IDs, and per-response timestamps. Output JSON fields such as `model`, `deterministic: true`, and the hard-coded verification-date note are historical script metadata, not independent validation of response identity or determinism. These original files and script comments are retained for provenance; this section supersedes their unsupported interpretation. A file-level manifest timestamp cannot recover a missing API-response timestamp.
- Significance: fact-cluster bootstrap is implemented in `intervention/stats.py` and `intervention/significance.py`; the joint fact-and-seed crossed-bootstrap implementation in `intervention/joint_uncertainty.py` is separate infrastructure and is not the source of a reported manuscript CI. For the five-seed macro-CCE comparison with the constant-polar baseline (0.5), the primary two-sided Wilcoxon p values are BERT 1.000, aspect-marker BERT 0.625, and RoBERTa 0.0625. The RoBERTa one-sample t-test p=0.025806 is exploratory; 0.987431 and 0.410590 are the other two models' t-test values and must not be labeled Wilcoxon.
- Expanded human validation: the 291/312 matching raw speaker-stance judgments (93.3%) describe the fixed panel of two raters and 156 conflict items; 135/135 describes the raw stance-consensus subset, and 156/156 the adjudicated set. The manuscript no longer reports the historical judgment-level bootstrap CI [90.4%, 95.8%], because its inferential target and treatment of dependence were not justified. The original scorer/output are retained; no replacement CI or new human ratings were generated. The validation covers 260 of 553 items; the 293 unvalidated items are 27 neutral no-cue items, 162 neutral cued items, and 104 unselected same-polarity items.

The per-configuration evidence inventory and limits are in the [Round 14 model-provenance record](docs/MODEL_PROVENANCE_ROUND14.md). The primary comparison supports an association with the recorded reasoning configurations on this diagnostic set, not an isolated effect of calendar year, internal reasoning, or fixed model weights.

## One-command run: `run_all_extended.sh`
Superset of the original `run_all.sh` (kept for backward compatibility), with explicit cost/safety tiers so a plain checkout never silently retrains ~55 local models or calls a paid API:

```bash
bash run_all_extended.sh --verify-only     # DEFAULT: reads frozen preds/cache, recomputes
                                            # stats/tables/figures, trains nothing, calls no API
bash run_all_extended.sh --retrain-local   # + retrains local models to backfill any missing
                                            # per-item predictions (natural set: 15 runs;
                                            # mitigation: 40 runs; no API calls)
bash run_all_extended.sh --refresh-api     # + re-calls LLM APIs for any missing/stale cache
                                            # entries -- requires OPENAI_API_KEY /
                                            # DEEPSEEK_API_KEY and prints a cost estimate
                                            # before proceeding; asks for confirmation
bash run_all_extended.sh --full            # explicit: --retrain-local + --refresh-api together
```

Each invocation writes `outputs/run_manifest_<timestamp>.json`: git commit hash, `pip freeze` snapshot, SHA-256 of every input/output file touched, hardware (`uname -a` / `sysctl -n machdep.cpu.brand_string`), the seed list, and the exact command line. New training/API outputs are written to timestamped staging directories (`*_staging/`) and are **not** promoted over the canonical `outputs/intervention/preds/` etc. until a human confirms the staged run reproduces the already-recorded aggregate metrics (see `intervention/dump_natural_preds.py` and `intervention/dump_mitigation_preds.py`'s own "NEXT:" instructions).

## Manuscript-consistency checks

Round 16 uses two checks with different evidentiary roles. Run both from the repository root:

```bash
python3 intervention/verify_claims.py --profile full
python3 intervention/verify_manuscript_numbers.py docs/manuscript.tex
```

`verify_claims.py` is the claim-level check for the English manuscript, Chinese counterpart, cover letter, and the inferential cells in `tab:mitig`. Every registered occurrence is identified by **claim ID, file, occurrence rule, and the captured numeric position**. The forward check requires the declared number of matches for each occurrence; the backward scan fails on a statistical expression that is not tied to a registered capture or a narrowly identified method statement. Text consistency remains mandatory even when the underlying value cannot be independently recomputed. The mitigation table contains 26 numeric p cells: 16 raw values across eight rows and two architectures, plus 10 Holm-adjusted values for the five inferential rows. The required coverage target is all 26 cells; the generated verifier summary, rather than this prose, records whether a particular build met it.

Numeric verification recomputes the test named by each claim. Alternative tests may be calculated where an implementation exists to diagnose a mislabeled value, but there is no claim that every registered item is run through every conceivable test. Three claim IDs remain explicitly `UNVERIFIED` because the necessary historical inputs do not survive: `S2.flipRate_vs_vader`, `S6.historical_roberta_TOST`, and `CI.vader_fr95`. Their manuscript text is still checked, and they are excluded from any reproduced-claim count. Any additional claim that becomes unrecomputable is a blocking failure rather than an automatic exemption.

The two mitigation families were fixed during the Round 16 re-analysis after the existing results had been inspected; they were not preregistered. The cue-reliance family contains macro-CCE, conditional macro-CCE, and macro-CR across both architectures (six tests). The accuracy family contains the two macro-F1 difference tests and two TOST tests (four tests). Holm adjustment is reported transparently for these post-data family definitions; descriptive pooled and polarity-specific rows are outside the Holm-adjustment families.

`verify_manuscript_numbers.py` is the metric-table and cross-hardware comparison. It reads the LaTeX tables rather than a hand-copied expected-value file and compares the applicable cells with frozen predictions. The retained-record claim registry and the CUDA replication comparison answer different questions: a tolerance-based cross-hardware match is not exact provenance verification, and a known discrepancy cannot license a changed value or a missing row. Parse failures, non-finite recomputations, new mismatches, and absent expected discrepancies must remain blocking conditions.

For a deliverable package, these local commands are followed by extraction into a fresh temporary directory, manifest verification, dependency installation in a clean environment, and execution of the package's `run_verification.sh` from outside the source checkout. A verifier log is evidence only for the exact files named by that package manifest. Running the mutation battery must write to a temporary output path so that it does not modify a manifest-listed evidence file. No clean-extraction or test pass is asserted by this narrative; the current build's exit codes, hashes, and generated summaries are the evidence.

**Known, disclosed reproduction gaps:** the retrain behind the polarity-stratified table (`intervention/stratified_multiseed.py`) reproduces BERT and aspect-BERT pooled CCE/CR within 0.003 of Table 1, but RoBERTa differs by about 0.016 for pooled CCE (0.571 vs 0.555), 0.038 for pooled CR (0.229 vs 0.191), and 0.054 for BFA (0.581 vs 0.527). The original run's per-item predictions were not preserved, so the causes cannot be isolated — see the manuscript's Sec. 5.1 for the full disclosure. These discrepancies remain visible rather than being converted into a general claim that reproduction is uniformly close or cross-hardware results are stable.

The main-study conditional macro-CCE has a separate empty-stratum issue. Aspect-BERT seed 2024 has three eligible positive-fact items and no eligible negative-fact item. The historical five-seed value 0.295±0.167 included the surviving single-stratum value as if it were a macro average. Under the strict definition that seed is undefined. A four-seed complete-case description (0.369±0.086) would be a post-hoc subset and is not substituted for the registered result; the historical value remains labeled as legacy aggregation and is not used as strict conditional evidence.

## Data licensing tiers (what can and cannot be redistributed)
- **Project-created materials; release still conditional:** the 79-fact intervention set and its 553 cued items (`data/intervention.csv`), the 144-item mixed-sentiment set (`data/mixed_sentiment.csv`), and the evaluation/statistics code were created or assembled for this project. Their final authorship/provenance, AI-assistance disclosure, license, and redistributable scope require author confirmation before public release; the current verification package is for private cross-checking and does not itself grant a reuse license.
- **Third-party text with unresolved reuse scope, NOT redistributed as raw text:** `data/reviews_all.csv` (base e-commerce corpus; original source/license to be confirmed before submission, see Declarations), `data/filatova_sarcasm.csv` (Filatova *SarcasmAmazonReviewsCorpus*; its repository describes use for sarcasm/irony analysis experiments but the current record contains no separate reuse or redistribution license), the 50-item naturalistic subset (`data/intervention_natural.csv`, mined from the base corpus), and any `outputs/llm_cache/*.json` entry keyed on that text. **Candidate non-text release fields, subject to source/license confirmation:** predicted labels, anonymized item IDs, and content hashes. A proposed `--anonymized-export` mode would strip review text and keep only `(anon_id, pred, hash)` tuples, but its legal and provenance sufficiency must be confirmed before any public archive upload.

## Data provenance
- `data/reviews_all.csv` — the 814-pair base corpus used by the project; its exact source, version, license, and redistributable scope remain unresolved.
- `data/final/{train,val,test}.csv` — group-by-id split (`src/data/split.py`).
- `data/intervention.csv` — generated by `intervention/build_set.py` (79 authored facts × 6 cue variants + no-cue reference, 3 domains).
- `data/intervention_natural.csv` — generated by `intervention/mine_clauses.py` from `reviews_all.csv`.
- `data/mixed_sentiment.csv` — generated by `rq2/build_mixed.py`.
- `data/filatova_sarcasm.csv` — **not redistributed**; regenerate with `rq2/build_sarcasm.py` after obtaining the Filatova *SarcasmAmazonReviewsCorpus* (github.com/ef2020/SarcasmAmazonReviewsCorpus) and pointing the path in that script at it.

## Scope of the test suite
The `pytest` suite covers the base ABSA code (dataset encoding, metrics, split, baseline, IAA) plus regression tests for the claim verifier, strict input contracts, missing-polarity handling, p-value notation coverage, table parsing, and declared mutation cases. Its test count changes as those cases are extended, so this document does not freeze a stale count. **Passing tests do not certify that every number in the paper reproduces** — the manuscript checks, package manifest, and clean-extraction run remain separate gates:

| Result | Command |
|---|---|
| RQ1 Table 1 (79 facts, multi-seed, 6 systems) | `intervention/build_set.py`, `intervention/multiseed.py` |
| RQ1 significance | `intervention/backfill_multiseed_metrics.py` (regenerates the previously-missing `multiseed_metrics.json` from frozen per-item preds, no retraining), then `intervention/significance.py` |
| Polarity-stratified table (`tab:strat`, 8 systems) | `intervention/stratified_multiseed.py`, `intervention/stratified_cce.py` |
| Reasoning-configuration table (`tab:reasoning`, 8 primary LLM configs + 2 version-unverified archival rows) | Frozen per-item predictions and cache; request protocols are in `intervention/llm.py`, `intervention/llm_det2.py`, `intervention/llm_deepseek.py`, and `intervention/llm_gpt55.py` (fresh calls need API keys and do not recover historical alias identity) |
| Graded-cue robustness check | `intervention/run_graded.py` |
| Naturalistic-subset per-item predictions | `intervention/dump_natural_preds.py` (Step 4 backfill; was aggregate-only before this round) |
| Mitigation table (`tab:mitig`, 10 paired seeds x 2 architectures) | `intervention/mitigation_stratified.py`, per-item backfill via `intervention/dump_mitigation_preds.py` |
| Figures 1–3 | `intervention/figures_final.py` |
| Sarcasm table | `rq2/build_sarcasm.py` (needs Filatova corpus), `rq2/run.py`, `intervention/run_llm.py` |
| Mixed-sentiment | `rq2/build_mixed.py`, `rq2/run_mixed.py`, `rq2/run_mixed_llm.py <model>` |
| Human gold (κ, model-vs-human, sarcasm/mixed) | annotation sheets + `rq2/score_annotation.py` |
| Expanded utterance-validation (260 items, non-author annotators) | `intervention/build_validation_sheets.py`, `intervention/score_validation.py`; the manuscript records the author's self-assessment, while author and target-journal confirmation remain open before submission (see `AUTHOR_AND_EXTERNAL_GATES.md`) |
| Joint (crossed) fact+seed uncertainty | `intervention/joint_uncertainty.py` (requires the per-item preds above; natural-set and mitigation legs require the Step 4 backfill) |
| Claim-level inferential check (English, Chinese, cover letter, all 26 `tab:mitig` p cells) | `intervention/verify_claims.py`, `intervention/claims.py`, `tests/test_claim_verification.py`, `tests/test_pvalue_verification.py` |
| Metric-table and cross-hardware comparison | `intervention/verify_manuscript_numbers.py` |
| Frozen-artifact manifest | `intervention/freeze_manifest.py` |

The study record was computed on Apple Silicon with MPS. Exact values can shift on other hardware or in an independent retrain; the BFA discrepancy and the mitigation comparison below show why no blanket cross-hardware stability claim is made.

## Step 4 status: naturalistic-subset and mitigation per-item predictions

**Done.** Both backfills are complete and promoted to canonical
(`outputs/intervention/preds_natural/`, 15 files; `outputs/intervention/mitigation_preds/`,
40 files) as of 2026-09-02. The retrain for both was run on **Google Colab
(CUDA T4 GPU)**, not the original study's Apple MPS hardware, after local
retraining became impractical (the Mac overheated under three concurrent MPS
training jobs). `intervention/dump_natural_preds.py` and
`intervention/dump_mitigation_preds.py` needed no code changes to run on
CUDA (`intervention/models.py`'s `DEVICE` already resolves `cuda` first).

**Cross-hardware retraining comparison for the mitigation result.**
`intervention/verify_manuscript_numbers.py` checks `tab:mitig` against this
Colab-CUDA backfill at a wider tolerance (0.06, vs. 0.003 for the same-hardware
`tab:strat`/`tab:rq1` checks), since divergence from a different-hardware
retrain is expected. **This is a replication comparison, not verification**, and
Round 16 keeps the two apart: the exact check of `tab:mitig` against the retained
Apple-MPS reanalysis aggregate lives in the claim registry, and nothing here can turn
a cross-hardware tolerance into a "verified" status.

Full endpoint-by-endpoint results are recorded in the Round 16 package at
`analysis/replication_comparison.csv`. The headline macro-CCE reduction has the
same direction in the retained Apple-MPS reanalysis aggregate and the Colab-CUDA backfill; its raw
paired Wilcoxon value is 0.001953 (reported as 0.002) for both architectures in
the retained reanalysis aggregate, and the six-test cue-reliance family gives Holm-adjusted
0.011719 (reported as 0.012). This is the paper's supported mitigation result.

The retained Apple-MPS reanalysis conditional macro-CCE aggregate is incomplete for a stricter
claim. It stores the aggregate conditional value and total `n_bare_correct`, but
not the eligible count for each polarity stratum or the corresponding per-item
mitigation predictions. We therefore cannot verify that both strata were
nonempty in every retained conditional cell. Its construct/provenance status is
`PARTIAL`; the recorded raw 0.002 and mechanically Holm-adjusted 0.012 are
supportive, not a fully closed "strictest" confirmation.

The CUDA backfill makes the empty-stratum failure observable. BERT baseline
seeds 2 and 5 and augmented seed 42 have no eligible negative-fact stratum. A
legacy implementation treated the surviving positive-stratum mean as a macro
average; under the strict definition those three cells are undefined. Because
conditional macro-CCE is one member of the six-test cue-reliance family, the
CUDA six-test family cannot be formally computed. We do not replace it with a
post-hoc complete-case subset or a family with that endpoint deleted.

BERT macro-CR changes from raw p=0.193359 in the retained Apple-MPS reanalysis record to raw
p=0.027344 in the CUDA backfill. Applying Holm mechanically to the six legacy
CUDA p values yields 0.054688 (reported as 0.055) for this endpoint, but that is
only a sensitivity calculation because the family contains the invalid
conditional member. It is not a formal adjusted replication result. Pooled CR
is a descriptive diagnostic outside the cue-reliance family, so its raw
threshold crossing in the backfill carries no multiplicity-adjusted inference claim.

The separate accuracy family contains four tests: the two architecture-specific
macro-F1 difference tests and the two TOST tests. Raw and Holm-adjusted
values are BERT difference 0.020/0.078, RoBERTa difference 0.037/0.111, BERT
TOST 0.198/0.395, and RoBERTa TOST 0.488/0.488. Neither macro-F1 difference is
significant after correction, and neither current TOST establishes equivalence.
The historical RoBERTa TOST p=0.043 lacks surviving per-seed inputs and is
retained only as an explicitly `UNVERIFIED`, non-replicating result.

## Known limitations affecting reproduction
- Significance uses n=5 seeds for the main study (minimum exact two-sided Wilcoxon p=0.0625 when all five differences are nonzero); the joint crossed-bootstrap (`joint_uncertainty.py`) propagates this small-sample limitation rather than resolving it -- see its module docstring and the manuscript's Sec. 3.7/5.5 for the "current five-seed set as an empirical population, not an unlimited one" caveat.
- MPS vs CUDA vs CPU, and independent retrains even on the same hardware/seed, can shift values (MPS is not bitwise-deterministic under a fixed seed). The BFA gap, the BERT macro-CR raw threshold crossing, and the invalid CUDA conditional cells prevent a blanket claim that endpoint-level significance classes or rankings are stable across retrains.
- The mitigation and naturalistic-subset per-item predictions were promoted on 2026-09-02, as recorded in Step 4 above. That promotion enables the relevant checks; it does not restore the missing per-polarity counts or per-item predictions for the retained Apple-MPS reanalysis conditional endpoint, validate the CUDA six-test family, or imply that a joint-bootstrap result has been adopted in the manuscript.
- Three registered historical claims remain `UNVERIFIED` for lack of surviving inputs. The exemption list is fixed by claim ID; it is not permission to treat their values as reproduced or to add new unrecomputable claims.
