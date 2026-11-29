# Optional CPU refitting

First use the standard-library audit. It is faster and does not need Torch.

For a new diagnostic fit, create your own CPU virtual environment, then install `requirements-refit.txt` with a CPU-compatible Torch build for your operating system. Use your package manager's supported CPU wheel instructions; no weights or GPUs are required.

```bash
python scripts/refit_example.py --context general --graph observed --seed 11 --epochs 1000 --output outputs/new_refit.json
```

The code loads the original baseline definitions, checks their source hashes, refits one saved graph and evaluates it against the fixed held-out proportions with the original evaluator. The output is explicitly marked `new_cpu_fixed_data_refit`; it never overwrites saved main fits. A 1,000-epoch general/observed example was run during packaging. Other combinations and full study reruns were not rerun for this package.

## Full archived supplementary studies

Prepare a **new** isolated workspace; this command copies evidence but performs no fitting:

```bash
python scripts/prepare_cpu_workspace.py --output workspaces/cpu-rerun
python workspaces/cpu-rerun/04_analysis/post_audit/run_diagnostics.py
python workspaces/cpu-rerun/04_analysis/random_response_control/run_control.py
```

The first study runs 60 fits. The second runs ten synthetic pipelines (160 fits and no VLM queries). They can take time. Their inputs/manifests are regenerated for the fresh workspace. The original control script's workstation root was changed to a path relative to its script; algorithmic definitions were not changed. Original completion markers/results are not copied into the fresh output directories.

Fresh random-control trajectories are not guaranteed to equal archived trajectories because the original selection implementation retains `seed=None`. Compare distributions and protocol behavior rather than demanding a bitwise match from coin/initial-fit seeds alone. A full rerun was not performed during release preparation.
