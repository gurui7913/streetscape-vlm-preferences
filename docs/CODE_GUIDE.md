# Code guide

## Start with the recorded-data analysis

`scripts/reproduce_results.py` is the shortest route from raw answers to the paper's quantitative claims. It checks the collection identities and split, rebuilds image-level choices, verifies every saved fitting graph, evaluates predictions, and recomputes conditional paired intervals. `tests/test_review.py` includes negative checks for duplicate responses, reversed inferred labels and damaged records.

## Experiment pipeline

The executable experiment code is under `source/03_Code/`; the protocol directory is its sibling. Do not move individual modules without updating their relative paths. `scripts/prepare_inference_workspace.py` constructs a fresh compatible workspace from these directories and the exact input images.

| Stage | Source | Responsibility |
|---|---|---|
| Frozen design | [`svi/design.py`](../source/03_Code/svi/design.py) | Image identities, shared holdout, query and fitting budgets |
| Prompt wording | [`svi/prompt_spec.py`](../source/03_Code/svi/prompt_spec.py) | Shared question, walking-purpose sentences and prompt fingerprint |
| Model loading | [`svi/inference.py`](../source/03_Code/svi/inference.py) | Qwen adapter, image inputs and recorded inference settings |
| Context session | [`svi/session.py`](../source/03_Code/svi/session.py) | Collection, fit and test stage entrypoints |
| State and selection | [`svi/engine.py`](../source/03_Code/svi/engine.py) | Persistent rounds, active selection, optional inferred labels and freeze-before-test checks |
| Baseline loader | [`svi/baseline.py`](../source/03_Code/svi/baseline.py) | Check source hashes and load the original computational definitions |
| Utility fitting | [`thurstonian/utils.py`](../source/03_Code/compute_utilities/utility_models/thurstonian/utils.py) | Normal utility means/variances, optimization and probability evaluation |
| Active selection | [`thurstonian_active_learning.py`](../source/03_Code/compute_utilities/utility_models/thurstonian/thurstonian_active_learning.py) | Utility/degree-based pair selection and high-confidence inferred labels |
| Reporting | [`svi/analysis.py`](../source/03_Code/svi/analysis.py) | Final/observed-only comparison and frozen cross-context predictions |

The collection sequence is initialize → collect initial comparisons → fit → repeat select/collect/fit for rounds 1–14 → finalize → freeze all contexts → collect held-out answers → analyze. The Colab notebook exposes one stage at a time rather than automatically spending GPU time.

## Historical helpers

`baseline_locked/extensions/` contains earlier adapters and helpers retained with the source history. Its T1/T2 reasoning-condition labels are distinct from the general/utilitarian/leisure walking contexts. Follow the documented `svi` session entrypoints for this experiment; do not substitute historical helper defaults for `data/design/frozen_design.json`.

## Source edits

Publication preparation shortened work-in-progress comments, translated implementation notes to English and clarified legacy configuration descriptions. It did not change prompts, response parsing, split rules, selection logic, optimization, thresholds or numerical records. See [SOURCE_HISTORY.md](SOURCE_HISTORY.md).
