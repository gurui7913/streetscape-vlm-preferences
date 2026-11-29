# New VLM inference in Colab

This is optional and is not required to audit the paper. The release was prepared without another model download or GPU inference run.

1. The local bundle supplies the 30 exact original images under `inputs/data/images_forward_only/`. Use `inputs` as the image root; their hashes are checked against the frozen design. A copy obtained without this input folder requires authorized copies of the exact files at the same relative paths. No scraper or bulk image downloader is provided.
2. In a fresh Colab workspace, use `scripts/prepare_inference_workspace.py --output <new-workspace> --image-root inputs`. It refuses missing/mismatched hashes or an existing destination. The output contains source/config/design plus the supplied images, but no saved results.
3. Open `notebooks/02_colab_new_inference.ipynb`. Set the existing prepared workspace path manually. The setup cell requires explicit opt-in before model-related imports, installations or inference. Use the recorded model revision and an appropriate Colab GPU. The original successful runtime used A100-SXM4-40GB; old L4 text is historical.
4. Validate all images with the original preflight command. Use the original `StreetViewModel` through `ContextSession`, not an older standalone adapter or historical fitting entrypoint.
5. For each context, finish all expected responses for round 0, fit once, then select/collect/fit rounds 1..14, and finalize once. Repeated calls to `collect` are bounded and resume the pending stage; do not fit until the stage is complete.
6. Freeze all three final parameter sets before starting test collection. Collect all 420 held-out responses per context, then call the original analysis entrypoint. Keep new outputs separate from `data/`.

The supplied notebook performs one manually selected stage at a time and never runs the complete study automatically. A fresh run is an experimental replication of the documented procedure, not a guarantee of the original exact answers, active pair set, GPU random state or final parameter values.
