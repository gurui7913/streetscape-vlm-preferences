# Third-party notices

The utility-engineering baseline derives from Center for AI Safety's [emergent-values](https://github.com/centerforaisafety/emergent-values), recorded upstream commit `5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df`. Its MIT notice is included verbatim at `licenses/emergent-values-MIT.txt`. This records the inspected source reference, not a claim that the commit exactly reproduces every publication experiment.

`source/03_Code/compute_utilities/` retains baseline code and local multimodal adaptations. `baseline_locked/` and `svi/` include the local image-inference adapter, collection/state machinery and analysis. The unmodified executed source ZIP is preserved in `archive/`. The published source includes documented comment/docstring edits with unchanged executable syntax; see `docs/SOURCE_HISTORY.md` and `provenance/SOURCE_MANIFEST.json`. The methods depend on external packages which retain their own licenses; those packages are not vendored. Some historical helper functions remain in the executed source tree. Use `svi.al_cli`, `svi.inference.StreetViewModel` and the documented session entrypoints for the actual pipeline.

Qwen2.5-VL-7B-Instruct weights/processor files are not included; any download is subject to their provider's terms. The 30 owner-requested original Google Street View photographs are included as unchanged experimental inputs. Contact sheets and image-containing manuscript pages are not included. Nothing in this repository grants rights to Google imagery. The panorama-ID caching exception and redistribution restrictions are documented in [Google's Street View policies](https://developers.google.com/maps/documentation/streetview/policies). Author-created analytical scatter plots and pair-allocation diagrams contain no street-view image pixels.


## Input images

The repository contains the 30 exact selected original images in `inputs/data/images_forward_only/`, with all hashes verified against `data/design/frozen_design.json`. No image was edited or re-encoded. Inclusion does not change third-party ownership or grant an image redistribution license.
