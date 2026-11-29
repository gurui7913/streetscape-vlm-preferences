# Reviewer guide

## Five-minute route

Run `python scripts/verify_release.py`, then `python scripts/reproduce_results.py`. Open `outputs/review/table2.csv` and `audit_report.json`. The audit reads the underlying records; it does not simply print a prewritten table.

## Full evidence chain

| Question | Evidence | Check |
|---|---|---|
| Which 30 images? | `data/design/selected_images.csv`, `frozen_design.json` | 30 image IDs, original pixel hashes, shared identities and frozen design |
| Which instructions/settings? | `source/03_Code/svi/prompt_spec.py`, `data/raw/*/run_manifest.json` | purpose sentence only, saved system message, processor/model revision, effective generation configuration |
| What did the VLM actually answer? | `data/raw/*/round_00` through `round_14` and `holdout/responses.jsonl` | 6,620 completed answers per context; unique `(a,b,order,rep)` keys; no missing repetitions |
| How do answers become proportions? | original `parse_responses_forced_choice`, `svi/baseline.py`, history fit `aux_data` | AB/BA mapped to image identity; original forced-choice parsing; five unparseable outputs receive 0.5/0.5 for fitting |
| How were pairs selected? | `data/raw/*/history/round_*_selection.json` | common initial 30; each later group has 20 new non-test pairs; 310 queried, 104 remaining |
| How were utilities fitted? | original Thurstonian fitter; `round_*_fit.json`, `final_fit.json` | 15 observed fits followed by final refit; means/variances; observed graphs retained and hard inferred labels added |
| Was test data excluded? | frozen shared 21 pairs; every saved training graph and pseudo-label set | no held-out pair appears in selection, observed fitting or inferred labels |
| Can held-out predictions be traced? | `data/analysis/analysis_bootstrap_2000.json` and CSVs | true proportions rebuilt from raw answers; predicted probabilities checked against frozen parameters; accuracy/loss recomputed |
| What supports cross-context statements? | `general_to_utilitarian`, `general_to_leisure`, target-own evaluations | unchanged source parameters, same target answers; both loss and direction metrics retained |
| What are the controls? | separate `controls/` subfolders | ten synthetic full-pipeline controls versus 60 fixed-real-data refits; never pooled with actual VLM responses |
| What is the interpretation boundary? | `docs/REPRODUCIBILITY_LIMITS.md` | new pairs of the same scenes, not unseen-image generalization, human validation or equivalence |

## Manuscript Table 2

- A: shared 21 held-out pairs; majority share averages the order-specific maximum choice shares, AB/BA difference is in percentage points, reversal requires strictly opposite sides of 0.5.
- B: final utilities against those 21 pairs; one observed tie per context. The original ≥0.5 rule and the 20-pair tie-excluded diagnostic are both reproduced.
- C: rank correlations use all 30 image utilities; transfer losses and bootstrap intervals use 21 paired tests. Negative loss differences favor general utilities.

The real experiment has seven raw outputs outside strict A/B format, of which the **original primary parser** cannot parse five. Order diagnostics use strictly valid A/B strings, whereas fitting uses the primary parser plus distribution imputation. This distinction is intentional; do not replace either definition with the other while interpreting the saved results.

## Precision and uncertainty

The standard-library CDF checks float32 archived probabilities at absolute tolerance 1e-6. Scores are calculated from archived probabilities after raw-answer verification, avoiding amplification of tiny CDF differences near clipping limits. The random-control math cross-check retains its original 2e-6 loss tolerance. Intervals are recomputed with `random.Random(42).choices`, 2,000 samples, and the original sorted-index percentile convention. They are conditional paired descriptive intervals, not uncertainty over a repeated full experiment.

## Provenance

`provenance/SOURCE_MANIFEST.json` distinguishes byte-identical inputs, local-path-redacted metadata and documentation-only source edits. The unmodified executed code is also available in `archive/executed_source.zip`; see `docs/SOURCE_HISTORY.md`. The release checksum manifest applies to public bytes. Original hashes inside run records refer to their original artifacts; they are not silently recalculated after redaction. All original source and data directories on the author's machine were read-only during packaging.
