#!/usr/bin/env python3
"""Convert LAION's CLAP2 audio and text towers to ONNX for Beginner DAW's sound search.

Run by a maintainer, never by the app or CI (docs/contracts/models.md). Needs Python 3.11+, torch,
open_clip_torch (4.3.0 tested), timm, onnx and onnxruntime. The weights come from Hugging Face
(laion/clap2-medium-audioxl-s1B or laion/clap2-xs-audioxl-s1B, Apache-2.0).

The ONNX graphs take what the C++ front end makes (bd_ml):
  audio.onnx: patches float32 [1, N, 256], patch_coord int64 [1, N, 2], patch_valid bool [1, N]
              -> embedding float32 [1, D] (unit length)
  text.onnx:  ids int64 [1, L] (bos ... eos, no padding) -> embedding float32 [1, D] (unit length)

Two changes make the models exportable with the TorchScript exporter at opset 18 and give the same numbers:
  1. RMSNorm layers become plain arithmetic (opset 18 has no RMSNormalization).
  2. The NaFlex rotary embedding is computed for the largest grid we use (8 x 188 patches = 30 s) once and
     looked up by patch coordinate. The rotary value for (row, col) does not depend on the grid size, which the
     script checks.

Usage: export_clap2.py --size medium --out out/clap2-medium
Then it checks ONNX Runtime against PyTorch on several clip lengths and prints sizes and SHA-256 sums for
models/registry.json.
"""
import argparse
import hashlib
import os
import sys
import time
import types

import numpy as np
import onnxruntime as ort
import open_clip
import torch

HUBS = {
    'medium': 'hf-hub:laion/clap2-medium-audioxl-s1B',
    'xs': 'hf-hub:laion/clap2-xs-audioxl-s1B',
}
FREQ_ROWS = 8
MAX_TIME_PATCHES = 188  # 30 s at 50 patches per second / 16 frames per patch, rounded up


class ManualRms(torch.nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight
        self.eps = eps if eps is not None else torch.finfo(torch.float32).eps

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y * self.weight if self.weight is not None else y


def replace_rms(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, ManualRms(child.weight, child.eps))
        elif type(child).__name__ == 'RmsNorm':  # timm
            weight = child.weight if getattr(child, 'elementwise_affine', True) else None
            setattr(module, name, ManualRms(weight, child.eps))
        else:
            replace_rms(child)


def patch_rope(model):
    vit = model.audio.encoder.vit
    table = vit.rope.get_embed(shape=(FREQ_ROWS, MAX_TIME_PATCHES)).detach()
    small = vit.rope.get_embed(shape=(FREQ_ROWS, 10)).detach()
    # Same value for the same (row, col) whatever the grid: compare a 8 x 10 grid with the big table.
    rows = torch.arange(FREQ_ROWS).repeat_interleave(10)
    cols = torch.arange(10).repeat(FREQ_ROWS)
    diff = (table[rows * MAX_TIME_PATCHES + cols] - small).abs().max().item()
    if diff > 1e-6:
        sys.exit(f'rotary embedding depends on grid size (max diff {diff}); the lookup patch is not valid')
    vit.register_buffer('rope_table', table, persistent=False)

    def generate(self, x, patch_coord):
        idx = patch_coord[..., 0] * MAX_TIME_PATCHES + patch_coord[..., 1]
        return self.rope_table[idx].to(x.dtype).unsqueeze(1)

    vit._generate_rope_naflex = types.MethodType(generate, vit)


class AudioTower(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, patches, patch_coord, patch_valid):
        return self.m.encode_audio(
            {'patches': patches, 'patch_coord': patch_coord, 'patch_valid': patch_valid}, normalize=True)


class TextTower(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        return self.m.encode_text(ids, normalize=True)


def trimmed_ids(tok, text):
    ids = tok([text])[0].tolist()
    pad = tok.pad_token_id if hasattr(tok, 'pad_token_id') else 50258
    while ids and ids[-1] == pad:
        ids.pop()
    return torch.tensor([ids], dtype=torch.long)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', choices=sorted(HUBS), required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    hub = HUBS[args.size]
    model, preprocess_factory = open_clip.create_model_from_pretrained(hub)
    model.eval()
    reference, _ = open_clip.create_model_from_pretrained(hub)
    reference.eval()
    replace_rms(model)
    patch_rope(model)
    tok = open_clip.get_tokenizer(hub)
    pre = preprocess_factory()

    def features(seconds):
        x = torch.randn(1, int(32000 * seconds)) * 0.1
        return {k: v[None] for k, v in pre((x, 32000)).items()}

    sample = features(3)
    ids = trimmed_ids(tok, 'punchy kick drum')
    audio_path = os.path.join(args.out, 'audio.onnx')
    text_path = os.path.join(args.out, 'text.onnx')
    torch.onnx.export(
        AudioTower(model), (sample['patches'], sample['patch_coord'], sample['patch_valid']), audio_path,
        input_names=['patches', 'patch_coord', 'patch_valid'], output_names=['embedding'],
        dynamic_axes={'patches': {1: 'n'}, 'patch_coord': {1: 'n'}, 'patch_valid': {1: 'n'}},
        opset_version=18, dynamo=False)
    torch.onnx.export(
        TextTower(model), (ids,), text_path, input_names=['ids'], output_names=['embedding'],
        dynamic_axes={'ids': {1: 'l'}}, opset_version=18, dynamo=False)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    audio = ort.InferenceSession(audio_path, opts, providers=['CPUExecutionProvider'])
    text = ort.InferenceSession(text_path, opts, providers=['CPUExecutionProvider'])
    worst = 1.0
    for seconds in (0.02, 0.3, 1, 7, 20, 30):
        d = features(seconds)
        with torch.no_grad():
            want = AudioTower(reference)(**d).numpy()[0]
        t = time.time()
        got = audio.run(None, {k: d[k].numpy() for k in ('patches', 'patch_coord', 'patch_valid')})[0][0]
        cos = float(np.dot(want, got))
        worst = min(worst, cos)
        print(f'audio {seconds:5.2f} s: cosine {cos:.6f}, {1000 * (time.time() - t):.0f} ms')
    for phrase in ('punchy kick drum', 'deep sub bass like a 2008 rap song', 'Ä bright café pad 🎹'):
        i = trimmed_ids(tok, phrase)
        with torch.no_grad():
            want = TextTower(reference)(tok([phrase])).numpy()[0]
        got = text.run(None, {'ids': i.numpy()})[0][0]
        cos = float(np.dot(want, got))
        worst = min(worst, cos)
        print(f'text "{phrase}": cosine {cos:.6f} (trimmed ids vs padded reference)')
    if worst < 0.9999:
        sys.exit(f'ONNX output differs from PyTorch (worst cosine {worst})')
    for path in (audio_path, text_path):
        print(f'{os.path.basename(path)} bytes={os.path.getsize(path)} sha256={sha256(path)}')


if __name__ == '__main__':
    main()
