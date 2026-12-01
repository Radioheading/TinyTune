"""Write the company-code training windows as mlx-lm LoRA data.

``mlx_lm lora --data OUT`` then trains on the same 768-token windows of the
DeepInfer training files as ``tinytune.llm.trainer --task code`` (decoded to
text; mlx-lm re-tokenizes them and truncates at ``--max-seq-length``).

usage: python benchmark/mlx_lm_data.py MODEL_DIR DEEPINFER_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from tinytune.llm import codebase


def main():
    model_dir, root, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    train, test = codebase.split(root, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in (("train", train), ("valid", test)):
        wins = codebase.windows(tokenizer, root, paths, 768)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for win in wins:
                f.write(json.dumps({"text": tokenizer.decode(list(win))}) + "\n")
        print(name, len(wins), "windows")


if __name__ == "__main__":
    main()
