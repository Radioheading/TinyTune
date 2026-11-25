# DA handoff (M5 verification, DAd), updated 06:2x

## 结论 / 做到哪
- **n0–n6 终表独立重算完成**:`results/preempt_final_24gb_da.json`(main `a462edb`)。B = n0+n5,g3 = n4+n6;与 K1d 的 `results/preempt_final_24gb.json`(`548860d`)**24 行 × 全字段 0 差异**。g3 冷 1.71/1.58/1.47/1.38×、热 3.34/2.96/2.60/2.30×(10/40/70/95%),0 / 1174 超限,最大 21.72 GiB。n6 频率 1243 MHz(n4 1262,−1.5%),8 格都在 n4 两两范围内。**#6 已贴。**
- **proxy 竞态核查(旧 proxy e631cd2)**:n0–n6 每项 24 个计时请求、161 个相邻对,**0 对重叠**;release/settle 结束到下一 `req_in` 最小 0.182 s(n3 rid 10→11),`flag_down` 后最小也是 0.182 s;"上一请求未答完"也没有(最小 0.368 s)。**终表不用重跑;#6 已回 PI4。**
- **t512 / split 复核**:与 K2d 的表逐项一致(0 处不一致)。A/O 每张 1.479×(等频 1.440×),每步 1.502×(1.462×);split 512² 线性 A/O 1.526×、含 attention 1.462×,1024² 1.336× / 1.260×;窗口频率 1147 / 1075 MHz。**#18 已贴。**
- **can512 已备**(`inkling/work/DA/data/can512/`):6 张 512² + caption `a photo of sks can`,来源/许可/sha256 在 `inkling/work/DA/data/PROVENANCE.md`。**没有重新下载**:全量 `google/dreambooth` 11-24 已在本地(revision `dc09c98…`,CC-BY-4.0)。M4b 已被 PI4 09:4x 取消,lead 05:1x 说数据留着不删;**未用于任何运行**。
- **f60 / s60(上一班)**:已完成、lead 复核,LoRA 在 #16 relay,不需要重跑。

## g32(32 prompt × A/Q/O,1024²)核对 —— 已完成
- 4 项都 rc=0:`08_K2_infer_g32_1..4`,各 1174 / 1170 / 1171 / 1173 s(05:04:46–06:22:59),每项 8 条 prompt;输出 `inkling/work/K2/infer/m5_1024/{bf16,w8,w8a8}/p{idx:02d}_s0.png`。
- **核对结果:每臂 32 张,p00–p31_s0.png 无缺、无多余文件;96 张全部 1024×1024;`g32_{1..4}.json` 的 96 条 gallery 索引的 prompt/文件/种子与 `benchmark/infer_prompts_32.txt` 的 p00–p31 逐一对应(0 处不匹配)。**
- **96 个 sha256 与命令已贴 #18**(DAd 05:2x 帖),lead 直接用于 relay。

## 在跑 / 排着(都不是我的)
- 我没有 GPU 进程、没有队列项;后台只剩等 g32 第 3、4 项的 `until` shell(完成即退,不占 GPU)。队列余下:g32_3/4、`09_K1_demo_e_prevmem`。**不要停。**
- 队列 runner 在 lead 会话;我全程只读原始文件,没动别人的项。

## 数在哪(全路径)
- 终表:`tt_DA/results/preempt_final_24gb_da.json`;原始 `inkling/work/K1/e/runs/n{0..6}_*/`(`switch.jsonl`、`trainer/proxy.jsonl`、`budget_summary.json`)、`inkling/work/K1/e/n{0..6}_*_gpustat.txt`。
- 推理:`inkling/work/K2/infer/{t512.json,gpustat_t512.txt,split512.json,split1024.json,gpustat_split.txt,g32_1..4.json}`;图 `inkling/work/K2/infer/m5_1024/`。
- can512:`inkling/work/DA/data/can512/`、`inkling/work/DA/data/PROVENANCE.md`;原图 `inkling/work/DA/dreambooth/dataset/can/`。

## 谁来收 / 下一步(≤3)
1. lead:#18 的 g32 核对帖直接用于 relay 行;若第 4 项在换班后才完,下一班先核 96 张 + sha256。
2. 终表 / 推理的两份复核已闭环,不需要再算。
3. 等 lead 新任务;机动。

## 坑
- 旧 proxy 的 `llm_release.wall` 是 release+settle **结束后**写的,窗口 = `[wall−s−settle_s, wall]`,别把 s 再加一遍(加了会误判 n3/n4/n6 有重叠)。
- split 窗口按 JSON `window` 严格闭区间取;512² 窗口只有 1.75 s,把右端 +0.25 s 的样本算进去会把 1147 变成 1154 MHz。
- 频率口径:gpustat 0.25 s 里 `idle_pct<50` 的样本取 `gpu_mhz` 均值;n0 的"段前温度"37.6 °C 是首个高 P 态样本,首样本是 36.7。
- g32 目录在 4 个 item 跑的过程中是部分状态(按 A→Q→O),别在中途数张数。
- can512 与 dog512 同配方,但 JPEG 字节不追求与别的编码器一致;原图是 1280²,裁剪是 no-op。
