# Reproducibility scope and limits

- Offline reproduction checks recorded inputs and recomputes reported descriptive quantities; it is not a fresh independent collection or a blinded external scientific audit.
- The full GPU run was stochastic. Active selection used `seed=None`, and the generation trajectory was not reset per request. Saved selections/answers can be reviewed; a seed does not guarantee a fresh trajectory.
- Per-fit RNG states and per-response state digests are retained, but the complete cloud `rng_states/*.json` collection is not mirrored. This is not a self-contained restart image for every historical GPU step.
- The exact 30 original input images are included in `inputs/data/images_forward_only/` and retain third-party rights. Panorama IDs may expire or resolve differently, and later retrieval/encoding can change pixels. The SHA-256 manifest identifies the original bytes; a different hash is a different input, not a successful exact-input reproduction.
- Frozen utilities are parameters for the same 30 image identities. They do not directly score unseen images. A new-image experiment requires new elicitation and fitting.
- The 21 test pairs are new combinations of the same images. Accuracy can include ties through ≥0.5; tie-excluded values are also given. High directional agreement does not prove perfectly stable choices or accurate human preference prediction.
- Utilities, variances and rankings have different meanings. Variance is not visual confidence. Raw normalized utilities from separately fitted contexts are not absolute preference changes.
- Inferred-label additions and a new final initialization occur together. Final-versus-observed-only differences cannot isolate the net causal effect of pseudo-labels.
- Context-specific active samples can differ. These comparisons do not isolate a one-sentence causal treatment effect.
- Pairwise bootstrap holds scenes and fitted utilities fixed; pairs share images. The intervals are conditional descriptive comparisons, not full-study or population uncertainty. Crossing zero is not equivalence.
- Random control outputs are synthetic and independent of the real answers. CPU sensitivity outputs keep saved graphs fixed. Original main fits were not selected or replaced using these checks.
- Original A100 and post-hoc CPU environments differ. Recorded versions and tolerances are provided; bitwise agreement across current dependency versions is not promised. The root review scripts use no third-party packages; optional refits require compatible numerical libraries.


## Input images

The repository contains the 30 exact selected original images in `inputs/data/images_forward_only/`, with all hashes verified against `data/design/frozen_design.json`. No image was edited or re-encoded. Inclusion does not change third-party ownership or grant an image redistribution license.
