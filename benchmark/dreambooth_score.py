"""Score DreamBooth generations: per-image DINO, CLIP-I and CLIP-T.

Generated images are named p{prompt:02d}_s{seed}.png, where prompt indexes the
standard list in examples/dreambooth/prompts.py. DINO and CLIP-I are the mean
cosine similarity to all real training images of the subject (Ruiz et al.
2023); DINO uses the CLS token of facebook/dinov2-base, CLIP uses
openai/clip-vit-base-patch16. CLIP-T is the cosine between the image and the
prompt without the unique token. Models load from --hf_home so the run never
touches the default HF cache.

Usage:
  python benchmark/dreambooth_score.py --images DIR --subject_dir DIR \
      --class_name dog --out scores.json
"""
import argparse
import glob
import json
import os
import re
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from examples.dreambooth.prompts import clip_text_prompts  # pylint: disable=wrong-import-position

DINO = 'facebook/dinov2-base'
CLIP = 'openai/clip-vit-base-patch16'
NAME = re.compile(r'p(\d+)_s(\d+)\.png$')


class Scorer:
    """DINO and CLIP encoders; all embeddings are L2-normalized fp32."""

    def __init__(self, device):
        # Imported late so that HF_HOME set from the command line applies.
        from transformers import (  # pylint: disable=import-outside-toplevel
            AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor)
        self.device = device
        self.dino = AutoModel.from_pretrained(DINO).eval().to(device)
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO)
        self.clip = CLIPModel.from_pretrained(CLIP).eval().to(device)
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP)

    @torch.no_grad()
    def dino_embed(self, images):
        """DINO CLS embeddings."""
        x = self.dino_proc(images=images, return_tensors='pt').to(self.device)
        return _normalize(self.dino(**x).last_hidden_state[:, 0])

    @torch.no_grad()
    def clip_image_embed(self, images):
        """CLIP image embeddings."""
        x = self.clip_proc(images=images, return_tensors='pt').to(self.device)
        return _normalize(_pooled(self.clip.get_image_features(**x)))

    @torch.no_grad()
    def clip_text_embed(self, texts):
        """CLIP text embeddings."""
        x = self.clip_proc(text=texts, return_tensors='pt',
                           padding=True).to(self.device)
        return _normalize(_pooled(self.clip.get_text_features(**x)))


def _pooled(out):
    # Newer transformers return a ModelOutput from get_*_features.
    return getattr(out, 'pooler_output', out)


def _normalize(e):
    return torch.nn.functional.normalize(e.float(), dim=-1)


def _load(paths):
    return [Image.open(p).convert('RGB') for p in paths]


def score_dir(scorer, image_dir, subject_dir, class_name, batch=50):
    """Return the scores of every generated image in image_dir."""
    real_paths = sorted(
        glob.glob(os.path.join(subject_dir, '*.jpg')) +
        glob.glob(os.path.join(subject_dir, '*.png')))
    assert real_paths, f'no real images in {subject_dir}'
    real = _load(real_paths)
    real_dino, real_clip = scorer.dino_embed(real), scorer.clip_image_embed(
        real)
    texts = scorer.clip_text_embed(clip_text_prompts(class_name))

    files = sorted(f for f in os.listdir(image_dir) if NAME.match(f))
    assert files, f'no p??_s?.png images in {image_dir}'
    records = []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        ims = _load([os.path.join(image_dir, f) for f in chunk])
        d, c = scorer.dino_embed(ims), scorer.clip_image_embed(ims)
        for f, dv, cv in zip(chunk, d, c):
            p, s = map(int, NAME.match(f).groups())
            records.append({
                'file': f,
                'prompt': p,
                'seed': s,
                'dino': (real_dino @ dv).mean().item(),
                'clip_i': (real_clip @ cv).mean().item(),
                'clip_t': (texts[p] @ cv).item(),
            })
    return {
        'images': image_dir,
        'subject_dir': subject_dir,
        'class_name': class_name,
        'n_real': len(real_paths),
        'records': records,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images',
                    required=True,
                    nargs='+',
                    help='one or more generated-image directories')
    ap.add_argument('--subject_dir',
                    required=True,
                    help='real training images of the subject')
    ap.add_argument('--class_name',
                    required=True,
                    help='class noun, e.g. dog / backpack')
    ap.add_argument('--out',
                    required=True,
                    nargs='+',
                    help='one output json per --images directory')
    ap.add_argument(
        '--hf_home',
        default=os.path.expanduser('~/inkling_dm/work/DM2x3/fourtune/hfhome'))
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    assert len(a.images) == len(a.out), '--images and --out must pair up'
    os.environ['HF_HOME'] = a.hf_home
    os.environ['HF_HUB_OFFLINE'] = '1'
    scorer = Scorer(a.device)
    for image_dir, out in zip(a.images, a.out):
        result = score_dir(scorer, image_dir, a.subject_dir, a.class_name)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
