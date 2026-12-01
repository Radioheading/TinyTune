#!/usr/bin/env python3
"""DreamBooth evaluation images with mflux on M5, one subject x one LoRA.

Loads FLUX.2-klein-base-4B once (bf16, LoRA applied unbaked), then writes
``p{prompt:02d}_s{seed}.png`` for the requested prompts x inference seeds:
the 25 standard DreamBooth prompts (benchmark/dreambooth_prompts.py), 512^2,
28 steps, guidance 4.0. Existing images are skipped, so a run can be split.
The LoRA is the ``*_adapter.safetensors`` inside an
mflux ``*_checkpoint.zip`` (or a plain adapter file); ``--lora none`` is the
no-LoRA base arm.

Prints one JSON line per image and a final summary line.

usage: python benchmark/dreambooth_gen.py --class-name can --lora PATH --seeds 0 \
                                       --out DIR [--prompts 0-24] [--steps 28]
"""
import argparse
import json
import tempfile
import time
import sys
import zipfile
from pathlib import Path

import mlx.core as mx
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import dreambooth_prompts as db_prompts  # pylint: disable=wrong-import-position


def resolve_adapter(path, scratch):
    """The adapter file (or None) for a checkpoint zip / adapter file."""
    if path in (None, 'none'):
        return None
    path = Path(path)
    assert path.exists(), f'no adapter at {path}'
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist()
                        if n.endswith('_adapter.safetensors'))
            archive.extract(name, scratch)
        return Path(scratch) / name
    return path


def parse_range(text):
    if '-' in text:
        lo, hi = text.split('-')
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in text.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--class-name',
                    required=True,
                    help='DreamBooth class noun (can / clock / dog ...)')
    ap.add_argument('--lora',
                    required=True,
                    help='checkpoint zip, adapter file, or "none"')
    ap.add_argument('--seeds',
                    default='0',
                    help='inference seeds (comma list)')
    ap.add_argument('--prompts', default='0-24', help='prompt indexes')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--guidance', type=float, default=4.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--meta', help='write load/adapter info to this JSON')
    args = ap.parse_args()

    prompt_texts = db_prompts.subject_prompts(args.class_name)
    prompt_idx = parse_range(args.prompts)
    seeds = parse_range(args.seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as scratch:
        adapter = resolve_adapter(args.lora, scratch)
        started = time.time()
        model = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b(),
                           lora_paths=[str(adapter)] if adapter else None,
                           lora_scales=[1.0] if adapter else None,
                           bake_lora=False)
        mx.synchronize()
        load_s = time.time() - started
        times = []
        for p in prompt_idx:
            for s in seeds:
                target = out / f'p{p:02d}_s{s}.png'
                if target.exists():
                    continue
                started = time.time()
                image = model.generate_image(seed=s,
                                             prompt=prompt_texts[p],
                                             num_inference_steps=args.steps,
                                             height=args.size,
                                             width=args.size,
                                             guidance=args.guidance)
                mx.synchronize()
                elapsed = time.time() - started
                target.parent.mkdir(parents=True, exist_ok=True)
                image.image.save(target)
                times.append(elapsed)
                print(json.dumps({
                    'event': 'image',
                    'file': str(target),
                    'prompt': p,
                    'seed': s,
                    's': round(elapsed, 2)
                }),
                      flush=True)
    summary = {
        'class_name':
            args.class_name,
        'lora':
            str(args.lora),
        'adapter':
            str(adapter) if adapter else None,
        'seeds':
            seeds,
        'prompts': [prompt_idx[0], prompt_idx[-1]],
        'size':
            args.size,
        'steps':
            args.steps,
        'guidance':
            args.guidance,
        'n_images':
            len(times),
        'load_s':
            round(load_s, 2),
        'gen_total_s':
            round(sum(times), 2),
        'gen_median_s':
            round(sorted(times)[len(times) // 2], 2) if times else None,
        'peak_gb':
            round(mx.get_peak_memory() / 1e9, 2),
    }
    print(json.dumps({'event': 'summary', **summary}), flush=True)
    if args.meta:
        Path(args.meta).write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
