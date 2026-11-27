# Provenance of `results/m5_1127/`

Copied 2026-11-26 22:1x EST by DPk for `results/report/report.md`. The copies are
byte-identical to the originals (SHA-256 below); only the file names of
`quality_s_vs_fo.json`, `demo_v6_card.json` and `workflow_v6_summary.json` differ.

| File here | Original path | SHA-256 | #1 post | Fields used in the report |
|---|---|---|---|---|
| `e1_summary.json` | `/Users/Shared/dev/scratch/inkling/work/M5/e1/e1_summary.json` | `39d81324fdeca5b17c1783ecd654a96af5a9939e77545f4b8fd94349fd434e0a` | 7206487421 | `S_over_FO_total`, `S_over_FO_total_pairs`, `S_over_F_total`, `F_over_FO_total`, `runs.*.{total_s,median_step_s,peak_metal_gb,gpu_timed}` |
| `e3_summary.json` | `/Users/Shared/dev/scratch/inkling/work/M5/e3/e3_summary.json` | `e89a6804370499fe60ef392d9b510b9a625f2ac8d4a09173562809ab0006ed09` | 7207029776 | `*.ttft_hot_median_s`, `*.decode_median_tok_s`, `*.train_rel` |
| `tradeoff.png` | `/Users/Shared/dev/scratch/inkling/work/M5/e3/tradeoff.png` | `425fc6f98b55493e9791afecea8595dfa957048515fcb19abe7bbe8e822e0cab` | 7207029776 | Old scatter figure; replaced as Figure 1 by `tradeoff_bars.png` on 11-27 00:0x, no longer cited in the text |
| `tradeoff_bars.png` | `/Users/Shared/dev/scratch/inkling/work/M5/e3/tradeoff_bars.png` | `af6a503b0c4949225d11922f67bff5dbde6b684687b3f65a805c6ef39203b5de` | 7207029776 | Figure 1 (three bar panels; drawn by lead 00:0x with `work/M5/e3/fig1_bars.py` from `e3_summary.json`; copied by DBk) |
| `tradeoff_bars.pdf` | `/Users/Shared/dev/scratch/inkling/work/M5/e3/tradeoff_bars.pdf` | `8e4b8488f5a1a68c3a50f059b533e2320a50aa5d896dc2a4b0634f2f4fcc7796` | 7207029776 | Vector copy of Figure 1 for the PDF build |
| `quality_s_vs_fo.json` | `/Users/Shared/dev/scratch/inkling/work/M5/q/lead_recompute.json` | `2d7fbfae901652f06a72d03ac984c0740314e299e625e1c9af517be1c123a948` | 7208205287 | `arm_mean.{S,O,base}` |
| `demo_v6_card.json` | `/Users/Shared/dev/scratch/inkling/work/M5/demo/v6/card.json` | `c86aba907006650c7f0cfa82e3cedebba257c83c92f06cdb7331fab38e7198f8` | 7205398794 | `kernels.bwd_ms` |
| `workflow_v6_summary.json` | `/Users/Shared/dev/scratch/inkling/work/K1/v6/summary_v6.json` | `da5e9e984ae05f980f1d2db3e206fed8574e8513e3cd22317a43d6e3fc7bb679` | 7188137479 | `means.{B,P,Q}.{workflow_s,lora_done_s,agent_pause_s,agent_llm_share,agent_llm_share_no_pause}`; `takes[].{max_total_gib,trainer_peak_metal_gb}` |
| `e4_summary.json` | `/Users/Shared/dev/scratch/inkling/work/M5/e4/e4_summary.json` | `4fed9d7fec15d63784fef53e312520d1e3393e62686771091537e144aa27df8c` | 7210200050 | `ratios.{S/FO,S/F,F/FO}`, `items[*].{total_s,median_ms,peak_gb,gpustat,swap_before_gb,swap_after_gb,first_half_median_ms,second_half_median_ms}` (copied 11-26 23:5x by DBk) |

Sources that stay outside this directory and are cited by path in the report:

- `results/abl60.json`, `results/ladder60.json`, `results/preempt_naive_48gb.json`,
  `results/m4/stats.json` are already in this branch.
- `/Users/Shared/dev/scratch/obs_mfa/basevslora/` holds the 3 x 2 images used by
  `results/report/base_vs_lora.png`.
- `tinytune/quant.py` and `tinytune/sched/trainer.py` define the W8A8G8 format and
  the yield modes.
