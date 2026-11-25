# 报告画质部分:文件索引

全部只作描述;判决只看 Gate 1′(#8 PI2 01:28 写死)。每个 run 100 张图(25 prompt × 推理种子 0–3),各训练、出图 1 次,实测。

| 文件 | 内容 | n | 生成 |
|---|---|---|---|
| `quality_table.md` | FourTune 式主表:5 主体(另附 M4 dog 节) × {base, bf16, naive} 的 DINO / CLIP-I / CLIP-T 均值,Δ 和配对 t 95% CI;次要是 Gate 1′ 丢失率差和阈值敏感度 | dog / cat / dog6 3 种子,can 25,clock 23 | `python -m benchmark.quality_table` |
| `quality_section.md` | 报告画质一节草稿(主表、Gate 1′ 判决、M4、推理画质占位、已知差异) | 见各节 | 手写,数来自本目录和 `results/m4/` |
| `quality_delta.png` | 主表 Δ(naive − bf16)的森林图;含 M5 dog 行(C* − A、B′ − A,2 种子) | 同上 | `python3 -m benchmark.report_figures delta` |
| `gate1p_paired.png` | Gate 1′ 逐 run 丢失数,按种子配对 | can 5–24,clock 3–22 | `report_figures paired` |
| `montage.png` | 5 主体 × {base, bf16, naive} 示例图(选图规则看图前写死) | 训练种子 0,prompt 0 / 5 / 10 | `report_figures montage` |
| `preempt_section.md` | 报告抢占一节草稿(24 GB 主表 + 消融、48 GB 对 naive、负结果、方法) | 每格 3 次;g3 / B 每格 6 次 | 手写,表由 `python3 benchmark/preempt_table.py` 从 `results/preempt_*.json` 出 |
| `criteria_table.md` | 新旧判据对照,为什么改、什么时候改 | — | 手写 |
| `runs.csv` | DB3 的逐 run 汇总,已逐行复核 | 119 run | DB3 |

M4(M5 训练的 LoRA)的 dog 表在 `results/m4/quality_table.md`;推理画质(#18)在 `results/infer18/`(出数后)。h200 上没有 CJK 字体，图内文字用英文。
