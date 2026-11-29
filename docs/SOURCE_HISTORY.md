# Source history

The historical experiment source is preserved, without modification, as `archive/executed_source.zip`. Its SHA-256 is recorded in `provenance/SOURCE_DOCUMENTATION_EDITS.json`.

Nine files in the published `source/03_Code/` tree have editorial changes to comments or docstrings. Work-in-progress instructions were replaced by concise descriptions of the code's behavior. For each edited file, the executable abstract syntax tree was checked against the historical source after excluding docstrings; no executable changes were found. The edit manifest records both historical and published hashes.

The public baseline lock checks the published source files when optional fitting is run. Original execution hashes inside recorded runs still refer to their historical artifacts and have not been rewritten. `provenance/SOURCE_MANIFEST.json` separately records historical input hashes, published hashes and transformations. The archive, baseline lock and manifest therefore serve different purposes.

Raw answers, selected-pair histories, utility parameters, numerical controls, original image files and reported scientific values were not edited during publication preparation. The original experiment directories remain separate from this repository.

The inherited utility-engineering implementation retains its upstream attribution and MIT notice in `THIRD_PARTY_NOTICES.md` and `licenses/`.
