# Archived development code

These files document superseded configurations and experimental prototypes. They are outside the active `03_Code` import tree and are not entrypoints for the reported experiment. The archive preserves the relocated files byte for byte. It includes the former multi-initialization fitter, connected-ring candidate design, preview runner, unused fit adapter, and earlier configuration/pipeline helpers. `legacy_split.py` preserves the unused connectivity-repair function extracted from `svi/protocol.py`.

Use `../03_Code/svi/al_cli.py` and the repository's current notebooks/scripts for new work. Historical modules are retained for inspection; relocation does not promise that their old relative imports or paths remain executable. The exact original runnable source is separately preserved in the unmodified repository-level `archive/executed_source.zip`, with the original experiment directory remaining the historical execution reference.

Three unchanged reporting functions (`ranks`, `spearman`, `paired_compare`) now live in `../03_Code/svi/analysis_metrics.py`. The system-message constant was moved to `model_constants.py` so model loading no longer imports the old runner.

The retained `baseline_locked/extensions/models/qwen25vl_7b/agent.py` supplies the current message-conversion function. `svi/qwen.py` is still the base class for `StreetViewModel`; it cannot be archived wholesale. Historical branches in shared modules such as `svi/design.py` remain for existing contract tests. Their presence does not change the documented pilot entrypoint.

The source hash lock still verifies relocated baseline evidence at its new paths. Workspace preparation copies this archive along with the active source so those checks continue to work. Archival changes source identities, so use fresh workspaces. Do not attempt to resume an original immutable run with this rearranged tree; use the original execution code and matching protocol for historical recovery.
