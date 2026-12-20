# Beginner DAW models

Converted model files that [Beginner DAW](https://github.com/trevorkavanaugh/beginner-daw) downloads when you
turn on one of its built-in AI helpers. The app pins every file by URL, size and SHA-256 in its
`models/registry.json`, so a file here is only used if it matches exactly.

Files are attached to the releases of this repository, one release per model version. Nothing here is
trained by us: these are the original published weights, converted to ONNX so the app can run them on its own.

## clap2-2026-12-20 (sound search)

CLAP2 by LAION, used for "search by sound" and "More like this".

| Model | File | Bytes | SHA-256 |
|---|---|---|---|
| CLAP2 Medium | `clap2-medium-audio.onnx` | 258972277 | `0b3d4ae8802050937e7f897ae7da025adba2085f9f9ccee23e48704045cc71e3` |
| CLAP2 Medium | `clap2-medium-text.onnx` | 353665016 | `f3eed9ff73fc3a0e062e805456648e0f3a510d77bf549e93f370689c4e7e7e0e` |
| CLAP2 XS | `clap2-xs-audio.onnx` | 67534143 | `e6238b4ca6c1df5e54a618f957494da6f893658b22cd2f8282825492a3eba611` |
| CLAP2 XS | `clap2-xs-text.onnx` | 127292880 | `2eb72edb6fa0543d0da83c83e13299b1794b617a1e52966546953ad208c19509` |

- Originals: [laion/clap2-medium-audioxl-s1B](https://huggingface.co/laion/clap2-medium-audioxl-s1B) and
  [laion/clap2-xs-audioxl-s1B](https://huggingface.co/laion/clap2-xs-audioxl-s1B), by LAION, under the
  Apache License 2.0 (`LICENSE-Apache-2.0.txt`).
- Changes: converted to ONNX (opset 18) with Beginner DAW's `tools/models/export_clap2.py`. RMSNorm layers are
  written as plain arithmetic and the audio tower's rotary position table is precomputed for up to 30 s of audio;
  outputs match the original PyTorch model (cosine similarity 1.000000 on the script's checks). The audio and text
  front ends (resampling, log-mel, patches, tokenizer) run in the app, not in these files.

## Licenses

Each model keeps its original license. Some later models (for example MuScriptor) are for non-commercial use only;
their release notes say so, and the app asks you to agree to their terms before downloading.
