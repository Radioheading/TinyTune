"""Download one DreamBooth subject and resize it for training.

usage: python scripts/prepare_data.py SUBJECT SIZE OUT_DIR
  e.g. python scripts/prepare_data.py dog 512 data/dog512
       python scripts/prepare_data.py monster_toy 1024 data/monster1024

Images come from the Hugging Face dataset google/dreambooth (CC-BY 4.0).
Each image is center-cropped to a square, resized with LANCZOS and saved as
JPEG (quality 95), next to a caption file "a photo of sks <class>".
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

CLASS = {"monster_toy": "monster toy"}


def main():
    subject, size, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    root = snapshot_download("google/dreambooth",
                             repo_type="dataset",
                             allow_patterns=[f"dataset/{subject}/*"])
    images = sorted((Path(root) / "dataset" / subject).glob("*.jpg"))
    out.mkdir(parents=True, exist_ok=True)
    caption = f"a photo of sks {CLASS.get(subject, subject)}"
    for i, path in enumerate(images):
        img = Image.open(path).convert("RGB")
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img.resize((size, size), Image.LANCZOS).save(out / f"{i:02d}.jpg",
                                                     quality=95)
        (out / f"{i:02d}.txt").write_text(caption)
    print(f"{len(images)} images -> {out}")


if __name__ == "__main__":
    main()
