#!/usr/bin/env python3
"""Compose results/report/base_vs_lora.png from the observer's comparison set.

CPU only, a few seconds. Reads /Users/Shared/dev/scratch/obs_mfa/basevslora/
(one image per cell, inference seed 0) and writes the figure used in report.md
section 4.6. Prompts are the short DreamBooth sentences from compare3.html.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC = Path("/Users/Shared/dev/scratch/obs_mfa/basevslora")
OUT = Path(__file__).with_name("base_vs_lora.png")
SUBJECTS = [
    ("monster", "monster toy", "a sks monster toy on the beach"),
    ("can", "can", "a sks can on the beach"),
    ("clock", "clock", "a sks clock on the beach"),
]
TILE = 320
MARGIN = 36
LEFT = 190
HEADER = 84
FOOT = 150
BG = (250, 249, 246)
INK = (34, 34, 34)
MUTED = (110, 110, 110)

font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
f_title = ImageFont.truetype(font_path, 30)
f_row = ImageFont.truetype(font_path, 24)
f_col = ImageFont.truetype(font_path, 22)
f_prompt = ImageFont.truetype(font_path, 20)
f_note = ImageFont.truetype(font_path, 18)

width = LEFT + len(SUBJECTS) * (TILE + MARGIN) + MARGIN
height = HEADER + 2 * (TILE + MARGIN) + FOOT
canvas = Image.new("RGB", (width, height), BG)
draw = ImageDraw.Draw(canvas)


def paste(path, x, y):
    im = Image.open(path).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
    canvas.paste(im, (x, y))
    draw.rectangle([x - 1, y - 1, x + TILE, y + TILE], outline=(210, 208, 202))


for c, (key, label, prompt) in enumerate(SUBJECTS):
    x = LEFT + c * (TILE + MARGIN)
    draw.text((x, 26), label, font=f_col, fill=INK)
    for r, arm in enumerate(("base", "lora")):
        y = HEADER + r * (TILE + MARGIN)
        paste(SRC / key / arm / "p02_s0.png", x, y)
    draw.text((x, HEADER + 2 * (TILE + MARGIN) - 5), prompt, font=f_prompt, fill=MUTED)

for r, label in enumerate(("base (no LoRA)", "+ LoRA (ours)")):
    y = HEADER + r * (TILE + MARGIN) + TILE // 2 - 16
    draw.text((MARGIN, y), label, font=f_row, fill=INK)

draw.text(
    (LEFT, height - 44),
    "Same prompt and inference seed 0. One image per cell. LoRA trained with W8A8G8 on M5.",
    font=f_note,
    fill=MUTED,
)
canvas.save(OUT, optimize=True)
print(OUT, canvas.size)
