# Source data, licenses, and reconstruction limits

## Datafiniti / Consumer Reviews of Amazon Products

- Official dataset page: <https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products>
- Dataset file used for the source audit: `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv`, package version 5 as recorded in the 2026-09-07 source audit.
- Reported license on that audited Kaggle package: **CC BY-NC-SA 4.0**. Follow the provider's attribution, modification-notice, non-commercial, and share-alike conditions: <https://creativecommons.org/licenses/by-nc-sa/4.0/>. Future downloads may differ and must be checked independently.
- The 2026-09-07 source audit matched all 789 distinct review texts in the local 814-row review–aspect file to rows in the audited 5,000-row Datafiniti file using case/whitespace normalization only. This establishes content correspondence to that audited package, but does not recover the historical download version, acquisition date, sampling history, or aspect-label construction.
- The 814-row source-derived file and all derived text files are excluded from this archive. Do not infer permission to redistribute them from this code package.

## Filatova SarcasmAmazonReviewsCorpus

- Official repository: <https://github.com/ef2020/SarcasmAmazonReviewsCorpus>
- Local source audit matched the retained files to commit `7d59500a6344c5fc1eee55c6a855ec83991931cb`.
- The inspected repository record describes experimental use but provides no separate redistribution license. Treat the corpus and any mined clauses as restricted to terms confirmed from the provider; obtain it directly and do not redistribute its review text through this archive.

## What can and cannot be reconstructed

The code can support a new run when a user supplies lawful local inputs, model weights, and (for new API calls) their own provider credentials. The archive cannot reproduce the manuscript's historical per-item predictions, old API responses, missing checkpoints, volunteer annotation/arbitration records, consent documentation, or exact historical sampling and download state. It therefore documents executable methods and source-reconstruction paths, not a complete replication dataset.
