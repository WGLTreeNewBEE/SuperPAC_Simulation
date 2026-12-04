# Aggregate metrics

This directory contains 19 existing experiment reports, updated to match the
current manuscript, plus a CSV index and a provenance manifest. No experiment
has been rerun to create these files.

## Coverage

- GPT-4o full framework, IO, few-shot IO, and few-shot CoT in both periods.
- Logistic regression, XGBoost, and rule baselines in both periods.
- Later-period rule/logistic executor replacements and their framework reference.
- Later-period weight shuffling and its framework reference.
- Within-period and swapped weights for both transfer directions.
- Negative ratios 0.25 and 1.00 and the three existing training-volume bins.

No missing LLaMA, Self-Refine, anonymization, unseen-PAC, or other result files
have been introduced. Code for an experiment may be present without a saved
result; this directory covers only the reports that were already supplied.

## Format and interpretation

`metrics` and `test_metrics` contain accuracy, precision, recall, and F1 as
reported to four decimal places. ML summaries use a `results` mapping; executor
summaries use `baselines`; training-volume results retain a list of bins.
Existing result filenames and method identifiers are preserved.

Each report identifies its manuscript table label and aggregation. Main
comparative means are averages of metrics calculated separately in three runs.
They must not be converted into a synthetic confusion matrix or used to infer
individual run results. Auxiliary settings retain reported summaries; the
framework reference uses its main-comparison mean. Weight-shuffling deltas are
recalculated from the displayed aligned metrics.

Legacy counts (TP/FP/TN/FN and sample totals), validation-threshold metadata,
per-record outputs, and redundant textual summaries have been removed so they
cannot be confused with the updated reported metrics. The files do not claim
that the removed legacy counts reproduce the manuscript means.

`paper_metrics.csv` provides a flat index of every retained method/setting.
`manifest.json` records provenance and the manuscript source hash used during
alignment. Its source path describes the authoring workspace; the manuscript
itself is not bundled in this code folder.
