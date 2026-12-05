# Archived development code

These are superseded configurations and experimental prototypes outside the active `03_Code` import tree. They are retained for inspection and are not entrypoints for the reported experiment. They include an earlier multi-initialization fitter, connected-ring candidate design, preview runner and pipeline helpers. `legacy_split.py` contains the former preview connectivity constructor.

Use `../03_Code/svi/al_cli.py` and the current notebooks/scripts for new work. Historical relative imports and paths are not supported as current entrypoints. The exact historical execution source remains in the author's local experiment archive.

Three unchanged reporting functions (`ranks`, `spearman`, `paired_compare`) now live in `../03_Code/svi/analysis_metrics.py`. The system-message constant was moved to `model_constants.py` so model loading no longer imports the old runner.

The retained `baseline_locked/extensions/models/qwen25vl_7b/agent.py` supplies the current message-conversion function. `svi/qwen.py` is still the base class for `StreetViewModel`; it cannot be archived wholesale. Historical branches in shared modules such as `svi/design.py` remain for existing contract tests. Their presence does not change the documented pilot entrypoint.

The source hash lock still verifies relocated baseline evidence at its new paths. Workspace preparation copies this archive along with the active source so those checks continue to work. Archival changes source identities, so use fresh workspaces. Do not attempt to resume an original immutable run with this rearranged tree; use the original execution code and matching protocol for historical recovery.
