# Source history

The historical experiment source is preserved, without modification, as `archive/executed_source.zip`. Its SHA-256 is recorded in `provenance/SOURCE_DOCUMENTATION_EDITS.json`.

Nine files in the published `source/03_Code/` tree have editorial changes to comments or docstrings. Work-in-progress instructions were replaced by concise descriptions of the code's behavior. For each edited file, the executable abstract syntax tree was checked against the historical source after excluding docstrings; no executable changes were found. The edit manifest records both historical and published hashes.

The public baseline lock checks the published source files when optional fitting is run. Original execution hashes inside recorded runs still refer to their historical artifacts and have not been rewritten. `provenance/SOURCE_MANIFEST.json` separately records historical input hashes, published hashes and transformations. The archive, baseline lock and manifest therefore serve different purposes.

Raw answers, selected-pair histories, utility parameters, numerical controls, original image files and reported scientific values were not edited during publication preparation. The original experiment directories remain separate from this repository.

## Archival reorganization on 2026-11-30

Twelve superseded files were relocated byte for byte from `source/03_Code/` into `source/archived/03_Code/`. They contain the earlier fit/design prototypes, preview runner, baseline configurations, pipeline helpers and their obsolete instructions. The unused `make_split` connectivity-repair function was removed from the active protocol module and preserved in `source/archived/03_Code/svi/legacy_split.py`.

The still-used `ranks`, `spearman` and `paired_compare` functions were copied with identical executable syntax into `svi/analysis_metrics.py`. Current analysis and the fixed-data control script now import them there. The system-message constant moved from the old runner into `svi/model_constants.py`; its value is unchanged. The Qwen base class and locked message converter remain in the active tree because the current model depends on them. This is a structural code change, separate from the earlier comment-only publication edits.

`provenance/ARCHIVAL_REORGANIZATION.json` records the moves and validation. Source/provenance manifests now point to the relocated files, while retaining historical hashes. The baseline lock retains every prior digest and updates only relocated paths. Workspace preparation continues to copy the complete `source/` tree, including the archived evidence required by the lock.

The immutable `archive/executed_source.zip`, saved answers, fitted parameters, input images and historical run manifests remain unchanged. New workspaces have a different source identity after reorganization. Do not resume a historical immutable run with the rearranged tree; recover it using its original source and matching protocol.

The inherited utility-engineering implementation retains its upstream attribution and MIT notice in `THIRD_PARTY_NOTICES.md` and `licenses/`.
