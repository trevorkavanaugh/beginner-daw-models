# Beginner DAW models

Converted model files that [Beginner DAW](https://github.com/trevorkavanaugh/beginner-daw) downloads when you
turn on one of its built-in AI helpers. The app pins every file by URL, size and SHA-256 in its
`models/registry.json`, so a file here is only used if it matches exactly.

Files are attached to the releases of this repository, one release per model version. Nothing here is
trained by us: these are the original published weights, converted to ONNX so the app can run them on its own.

## clap2-2026-12-20 (sound search)

CLAP2 by LAION, used for "search by sound" and "More like this".

Files: `clap2-medium-audio.onnx`, `clap2-medium-text.onnx`, `clap2-xs-audio.onnx`, `clap2-xs-text.onnx`. Their
sizes and SHA-256 are in the release's `SHA256SUMS` and `SIZES.txt`, and pinned in the app's registry.

- Originals: [laion/clap2-medium-audioxl-s1B](https://huggingface.co/laion/clap2-medium-audioxl-s1B) and
  [laion/clap2-xs-audioxl-s1B](https://huggingface.co/laion/clap2-xs-audioxl-s1B), by LAION, under the
  Apache License 2.0 (`LICENSE-Apache-2.0.txt`).
- Changes: converted to ONNX (opset 18) with `tools/export_clap2.py` (a copy of Beginner DAW's
  `tools/models/export_clap2.py`) by the "Release CLAP2 models" workflow, on a clean runner with the pinned
  versions in `tools/requirements.txt`. RMSNorm layers are
  written as plain arithmetic and the audio tower's rotary position table is precomputed for up to 30 s of audio;
  outputs match the original PyTorch model (cosine similarity 1.000000 on the script's checks). The audio and text
  front ends (resampling, log-mel, patches, tokenizer) run in the app, not in these files.

## Licenses

Each model keeps its original license. Some later models (for example MuScriptor) are for non-commercial use only;
their release notes say so, and the app asks you to agree to their terms before downloading.
