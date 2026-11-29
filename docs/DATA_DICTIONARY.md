# Data dictionary

## Primary records

`data/design/frozen_design.json`: original frozen design and IDs. `options` fixes image identities and relative paths; `images` includes author-created sampling locations and pixel SHA-256; `split.initial_pairs` and `split.holdout` fix shared pair IDs. Image files are deliberately absent.

`data/raw/<context>/<round_or_holdout>/responses.jsonl`: one completed answer per row. `a,b` are canonical image identities; `order` describes display position, `rep` is 0..9. `raw` is unedited decoded model text; `tokens` are generated token IDs. `truncated`, `finish_reason`, timings and peak memory are diagnostics. `rng_after` is a digest/reference, not itself a complete recoverable CUDA state. `strict_diagnostic` is distinct from the primary parser.

`attempts.jsonl` contains attempts, not just unique completed requests. There is an extra recorded attempt; **19,860 is the completed research-response count, not an exact GPU invocation count**. The separate 12-response technical smoke trial is not included in this number; its full raw archive is not included in this release.

`history/round_*_selection.json`: actual selected pairs and source utilities. `round_*_fit.json`: current utilities, pair order, graph and parsed/raw counts. `final_fit.json`: final parameters, `observed_control`, screened candidates, inferred labels and final graph. `state.json` is an archived terminal state, not a promise that the public folder can resume every historical GPU request.

`data/analysis/heldout_predictions.csv`: original float32-path predictions, labels and individual losses. `analysis_bootstrap_2000.json`: final/observed within-context and transfer evaluations, loss differences, original percentile intervals, ranks and scoring rules. `frozen_bundle.json`: frozen source utilities and identities.

## Supplementary records

`controls/random_response/replicate_*/RANDOM_RESPONSES.jsonl` contains **synthetic** answers; `partition` distinguishes train/holdout. Each run contains 6,620 rows and 16 fit files. All ten runs are retained, including the largest loss. Their range is not a confidence interval.

`controls/fixed_data/FIT_SUMMARY.csv`, `ALL_FITTED_UTILITIES.json`, `LOSS_TRACES.json`: all 60 CPU refits. Keys are `(context, graph, seed, epochs)`. `graph` is observed or fixed-final-augmented; no new questions or pseudo-label generation occurs.

Public JSON is UTF-8; legacy CSVs may carry a UTF-8 BOM. Scientific raw records are byte-identical. Personal local paths in auxiliary environments/protocols and the baseline provenance field are redacted, with source/public hashes recorded. No response content, utility, score, split, image identity or main model configuration was edited.


## Input images

The repository contains the 30 exact selected original images in `inputs/data/images_forward_only/`, with all hashes verified against `data/design/frozen_design.json`. No image was edited or re-encoded. Inclusion does not change third-party ownership or grant an image redistribution license.
