# Recorded environments

Primary statistical environment from the saved real manifest:

```json
{
  "python": "3.13.16",
  "numpy": "2.4.6",
  "networkx": "3.7",
  "torch_public_version": "2.14.1"
}
```

Model revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`. Effective model/processor/generation metadata, runtime hardware and package versions are preserved in `data/raw/*/run_manifest.json` and `loaded_runtime.json`. These records take precedence over historical notebook comments.

Post-hoc CPU environments are separately recorded in `controls/fixed_data/ENVIRONMENT.json` and `controls/random_response/ENVIRONMENT.json`; local executable paths were redacted. The offline review path needs only Python's standard library. `requirements-refit.txt` is a compatibility range for a new CPU diagnostic, not a claim that every version reproduces the original A100 bit for bit. The original Colab requirement files are retained under `source/03_Code/`.
