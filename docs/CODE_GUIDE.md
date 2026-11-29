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
| Reporting metrics | [`svi/analysis_metrics.py`](../source/03_Code/svi/analysis_metrics.py) | Unchanged ranking and paired-bootstrap functions extracted from historical modules |

The collection sequence is initialize → collect initial comparisons → fit → repeat select/collect/fit for rounds 1–14 → finalize → freeze all contexts → collect held-out answers → analyze. The Colab notebook exposes one stage at a time rather than automatically spending GPU time.

## Historical helpers

Superseded fit/design prototypes, the preview runner, and unused baseline configuration/pipeline files have moved to [`source/archived/`](../source/archived/README.md), outside the active Python import tree. These include the old multi-initialization fitter and connected-ring design. The unused connectivity-repair constructor was also extracted there from `svi/protocol.py`.

The Qwen base class and the locked baseline model adapter remain because the current pipeline uses their loading and message-conversion functions. Existing historical branches of the shared `svi/design.py` module are retained for contract tests; `prepare-current` explicitly selects the reported pilot profile. Historical T1/T2 labels are separate from general/utilitarian/leisure walking contexts.

Relocated baseline evidence is still hash-checked. Workspace preparation copies `source/archived/` together with the active source, so those checks resolve in fresh CPU and inference workspaces. Source identities change after reorganization; use the exact original source and matching protocol when recovering an old immutable run.

## Source edits

Publication preparation included editorial changes followed by the archival reorganization described above. Reporting function bodies, prompts, response parsing, pilot split/selection rules, optimization and thresholds were preserved. Saved numerical records and the executed-source ZIP were not changed. See [SOURCE_HISTORY.md](SOURCE_HISTORY.md).
