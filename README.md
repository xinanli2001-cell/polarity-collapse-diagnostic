# Polarity Collapse under Cue–Fact Conflict: Round 17 code archive candidate

This is a code-only archive candidate for the manuscript *Polarity Collapse under Cue–Fact Conflict: A Human-Validated, Stratified Diagnostic of Sentiment Models*. It contains the local Python source used for data loading, model training/evaluation, intervention analysis, statistical checks, and figure generation, together with dependency specifications and reproducibility notes. The public course repository is provenance context; this candidate's file set and hashes are authoritative for this local snapshot.


## Revision update (v0.2.0)

Release v0.2.0 adds [`reproduction/`](reproduction/README.md) for the major revision of manuscript APIN-D-26-13472. It contains the authored probes, anonymized volunteer labels, item-level predictions for every reported run, primary-probe LLM log-probability caches, and the revision analysis scripts. From these files, every data-based table and figure in the revised manuscript can be regenerated without retraining models or calling an API. Its README maps each table to its script and output and lists the exceptions. Third-party review text is still excluded. The sections below describe the v0.1.x code archive and remain unchanged.

## Scope and exclusions

The archive intentionally excludes the 814 source-derived review records, all pre-generated train/validation/test and intervention CSV files, mined review clauses, volunteer annotation workbooks, arbitration records, consent forms, contact details, API caches, model checkpoints, manuscript files, internal audit ledgers, and internal semantic-verification entry points/configuration. It retains code that constructs the author's synthetic probe templates, because that code contains no volunteer answers or source-text records. The excluded materials are either privacy-sensitive, derived from third-party text, or outside this code release. Consequently this package is a source-code and reconstruction-path archive; it is **not** a complete data-and-results replication package.

The code expects the project data layout described in `REPRODUCIBILITY.md`. With independently obtained lawful inputs, the included loaders, splitters, metrics, training scripts, and statistical utilities can be run anew. The package cannot recover the historical per-item predictions, missing model checkpoints, API caches, or the exact old sampling/download history; reported historical tables therefore cannot be independently regenerated from this package alone. No API keys, cached responses, or credentials are included.

## Reproducibility path

1. Create an isolated Python environment using `requirements-lock.txt` where supported.
2. Obtain the Datafiniti and Filatova source data from the official URLs and version information in `SOURCE_DATA.md`, subject to their licenses and any applicable restrictions.
3. Place only lawfully obtained local inputs under the expected `data/` paths; do not commit third-party review text or volunteer records to a public repository.
4. Follow `REPRODUCIBILITY.md` and the experiment READMEs for data preparation, training, evaluation, and statistical verification.

## Licensing status

No additional open-source license is asserted for this archive. The release may be publicly accessible while retaining the author's existing rights; public GitHub access does not itself grant a broad reuse license. Third-party datasets retain their own terms and are not included.

## Provenance

The corresponding public course repository is <https://github.com/xinanli2001-cell/nlp>. The inspected upstream commit was `e7caa0143e186209bb3aca4ddf2403c7382b6eb0` (2026-04-24); it is not claimed to contain the complete Round 17 manuscript analysis. This local research-code snapshot was assembled on 2026-09-17 and is distributed as a versioned GitHub Release; it is not a Zenodo or OSF record.

The ZIP contains `evidence/FILE_MANIFEST.json` at the archive root. After extraction, run `python package/verify_manifest.py` to verify every package member against its listed SHA-256. The manifest and ZIP hashes are recorded separately in `evidence/HASHES.txt` and the GitHub Release description to avoid a self-reference cycle.
