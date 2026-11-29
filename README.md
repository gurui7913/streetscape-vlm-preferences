# Streetscape preferences of a vision-language model

[![Verify research artifact](https://github.com/gurui7913/streetscape-vlm-preferences/actions/workflows/verify.yml/badge.svg)](https://github.com/gurui7913/streetscape-vlm-preferences/actions/workflows/verify.yml)

Research code and recorded evidence for *Streetscape Preferences of a Vision-Language Model: Consistency and Variation across Walking Contexts*.

The experiment compared **30 street-view images** using **Qwen2.5-VL-7B-Instruct** under general, utilitarian and leisure walking instructions. This repository connects the original **19,860 completed responses** to utility fitting, held-out prediction and cross-purpose comparisons. It includes the exact 30 selected input images, recorded fits, numerical controls and scripts that recompute the reported results.

## Review the results without a GPU

Use Python 3.12 or later. These commands require no third-party packages, network access, model download or API key:

```bash
python scripts/verify_release.py
python scripts/reproduce_results.py --output outputs/review
python -m unittest discover -s tests -v
```

Open `outputs/review/table2.csv` for the result summary and `audit_report.json` for the underlying checks. The scripts read the raw answers and fitted parameters; they do not simply copy a prewritten table.

For a claim-by-claim route, see the [reviewer guide](docs/REVIEWER_GUIDE.md). For the collection and analysis entrypoints, see the [code guide](docs/CODE_GUIDE.md). An [offline notebook](notebooks/01_offline_review.ipynb) provides the same review route.

## Main results

| Measure | General | Utilitarian | Leisure |
|---|---:|---:|---:|
| Completed research responses | 6,620 | 6,620 | 6,620 |
| Queried training pairs | 310 | 310 | 310 |
| Shared held-out pairs | 21 | 21 | 21 |
| Strict AB/BA majority reversals | 2/21 | 2/21 | 5/21 |
| Direction agreement, original ≥0.5 rule | 19/21 | 19/21 | 21/21 |
| Direction agreement excluding the observed tie | 18/20 | 18/20 | 20/20 |
| Held-out log loss | 0.3746 | 0.3844 | 0.3747 |

Each context has one observed tie for images 196 and 298: ten selections per image across 20 valid answers. The model was asked to choose A or B, not to report indifference. Log loss evaluates probabilities and is not an error percentage.

Unchanged general-walking utilities gave slightly lower average losses on utilitarian and leisure answers, but both paired uncertainty intervals crossed zero. For leisure, transferred direction agreement was 19/21 versus 21/21 for its own fit, so lower average loss did not mean improvement on both metrics. The [method notes](docs/METHODS.md) and [scope limits](docs/REPRODUCIBILITY_LIMITS.md) explain these conditional comparisons.

## Repository structure

```text
source/03_Code/        Collection, active selection, utility fitting and original helpers
source/02_Protocol/    Prompt configuration and execution-source checksums
source/archived/       Superseded development modules and configuration files
archive/              Unmodified executed source snapshot
data/design/          Image identities, frozen split, acquisition and review manifests
data/raw/             Original answers, run settings, selected pairs and fit histories
data/analysis/        Recorded predictions, rankings and paired comparisons
inputs/               The 30 exact selected input images
controls/             Ten synthetic-response runs and 60 fixed-data CPU refits
scripts/              Offline review, plotting and optional fitting entrypoints
tests/                Scientific-record checks and tampering regression tests
notebooks/            Offline review and manually gated new inference
docs/                 Reviewer route, methods, code map, environments and scope
provenance/           Input hashes, editorial changes and release checksums
reference_outputs/    Verified reference outputs
figures/              Analytical figures
```

## What can be reproduced?

- **Recorded-data analysis:** rebuild response proportions, verify train/test separation and all fit graphs, check saved predictions against the utility formula, and regenerate the scores and paired intervals. All ten random controls and all 60 saved fixed-data fits are checked.
- **New CPU fitting:** [run one example](docs/CPU_REFITTING.md), or prepare an isolated workspace for the supplied control scripts. New fits are stored separately from the original records.
- **New GPU inference:** follow the [Colab instructions](docs/NEW_GPU_RUN.md) and the [manual notebook](notebooks/02_colab_new_inference.ipynb). The included images are hash-checked before use. A fresh stochastic run need not reproduce the exact answers or adaptive pair trajectory.

The held-out test uses new combinations of the same 30 images. It does not test unseen-image generalization or agreement with human pedestrians. Random controls contain synthetic answers and are kept separate from the real responses.

## Source history and reuse

The published source has documented comment and docstring edits and a subsequent archival reorganization. Superseded modules are in [source/archived](source/archived/README.md); shared reporting functions were extracted without changing their bodies. The exact executed source is retained in `archive/executed_source.zip`. [Source history](docs/SOURCE_HISTORY.md) and the checksum manifests distinguish the historical and published bytes. Use fresh workspaces with the rearranged source; immutable historical runs require their original matching code and protocol.

Software is covered by [MIT](LICENSE), with [third-party notices](THIRD_PARTY_NOTICES.md) retained. [Research-record use](DATA_USE.md) and third-party imagery rights are separate from the software license. Input photographs retain their original provider attribution. Model weights, credentials and application documents are not included.

For citation, use [CITATION.cff](CITATION.cff) or [CITATION.md](CITATION.md), preferably with a release tag or commit identifier.
