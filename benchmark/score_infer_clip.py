"""CLIP scores of a ``bench_infer.py --gallery`` run (CPU, ViT-L/14).

Per arm: CLIP-T (cosine of image and prompt embeddings, x100, mean over
images); against arm A for the same prompt and seed: CLIP-I (image-image
cosine), PSNR and mean absolute pixel difference (0-255).

Example: python benchmark/score_infer_clip.py --run infer/gallery.json
    --clip-snapshot <hub>/models--openai--clip-vit-large-patch14/snapshots/<id>
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer


def _unit(f):
    return f / f.norm(dim=-1, keepdim=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip-snapshot", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    tok = CLIPTokenizer.from_pretrained(args.clip_snapshot)
    proc = CLIPImageProcessor.from_pretrained(args.clip_snapshot)
    model = CLIPModel.from_pretrained(args.clip_snapshot,
                                      dtype=torch.float32).eval()
    index = json.loads(args.run.read_text())["gallery"]
    folder = args.run.parent / "gallery"

    def text_feat(prompt):
        batch = tok([prompt],
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt")
        return _unit(
            model.text_projection(model.text_model(**batch).pooler_output))[0]

    def image_feat(image):
        px = proc(images=[image], return_tensors="pt")["pixel_values"]
        return _unit(
            model.visual_projection(
                model.vision_model(pixel_values=px).pooler_output))[0]

    texts = {e["prompt"]: text_feat(e["prompt"]) for e in index}
    rows = {}
    for e in index:
        image = Image.open(folder / e["file"]).convert("RGB")
        rows[(e["arm"], e["prompt"],
              e["seed"])] = (image_feat(image),
                             np.asarray(image, dtype=np.float64))
    result = {}
    for arm in sorted({k[0] for k in rows}):
        clip_t, clip_i, psnr, mad = [], [], [], []
        for (a, prompt, seed), (feat, pixels) in rows.items():
            if a != arm:
                continue
            clip_t.append(100 * float(feat @ texts[prompt]))
            ref_feat, ref_pixels = rows[("A", prompt, seed)]
            clip_i.append(float(feat @ ref_feat))
            mse = ((pixels - ref_pixels)**2).mean()
            psnr.append(10 * np.log10(255.0**2 / max(mse, 1e-12)))
            mad.append(float(np.abs(pixels - ref_pixels).mean()))
        result[arm] = {
            "images": len(clip_t),
            "clip_t": statistics.mean(clip_t),
            "clip_t_pstdev": statistics.pstdev(clip_t),
            "clip_i_vs_a": statistics.mean(clip_i),
            "clip_i_vs_a_min": min(clip_i),
            "psnr_vs_a_db": statistics.mean(psnr) if arm != "A" else None,
            "mean_abs_vs_a": statistics.mean(mad),
        }
        print(arm, result[arm], flush=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
