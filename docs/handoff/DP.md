# DPi — 报告 / 海报填数(M5),11-26 05:1x–10:2x

**结论**:v6 workflow 数和注意力反向画质数都已填进报告 / 海报,推在分支 `m5-final-1126`(`72758e1` workflow、`64d36bd` 画质 JSON cherry-pick、`87fa317` 画质文字);报告 / 海报已无 TBD。没重测、没改已有 JSON 的数、没编海报 PDF。

## 分支 / commit / worktree
- 我的 worktree `/Users/Shared/dev/scratch/tt_DPi`(detached,跟 `origin/m5-final-1126`);main 的 handoff 用 `/Users/Shared/dev/scratch/tt_DPi_main`(用完可 `git worktree remove`)。
- 分支 `m5-final-1126`:`4c29511`(接 DPh)→ `72758e1`(workflow 数)→ `64d36bd`(cherry-pick K4i 的 `results/attn_bwd_quality.json`,原在 `k4h/attn-bwd-quality` `06598d2`)→ `87fa317`(注意力反向画质文字)。
- 分支未合 main;海报 PDF 未编。

## 已改
1. **workflow(v6,lead 04:3x 从原始日志复核)**:新增 `results/report/workflow_section.md`。P / B **1.520×**(696.2 / 458.0 s,配对 1.518 / 1.523),P / Q **1.426×**(Q 653.2 s;串行多等 195.2 s,LoRA 晚 179.0 s);Q agent 段 LLM **34.0%**(含脚本 5 × 30 s 停顿)/ **64.9%**(不含);B / P 附表 34.4 / 33.3%(53.7 / 58.3%);**B 各进程合计 54.8 GiB > 48 GB**,内存压力写明;24 GB 单独写(#6 弹性内存,另一组配置,不是 v6)。
   - 改了 `results/report/README.md`(摘要 / 总表 / 文件表)、根 `README.md`、`poster/poster.typ`(结果卡第三格 1.52×;副标 "24 GB mode … separate config";Problem 34 / 65%;Result 4 首行;Takeaways;Limitations)、`poster/SOURCES.md`、`REPRODUCE.md`。
2. **注意力反向画质(K4i 06:5x,lead 10:1x 从 `work/K4h/score/*/scores.json` 复算)**:`speed_section.md` 1.2 节、海报 F / O 行、SOURCES、README 摘要。**只写"画质不变 / same quality",不写 O 比 F 好。**
   - 缩小版 3+3 对 × 25 张(can 5 / 6 / 7 + clock 3 / 4 / 5),CLIP ViT-B/16,498 步;O − F 丢失率 **−8.00 pp [−19.33, +0.00]**,上界 0 pp < 5 pp;DINO +0.0483 [−0.0172, +0.1422]、CLIP-I +0.0237 [−0.0104, +0.0633]、CLIP-T +0.00057 [−0.0073, +0.0075],CI 都含 0;A/A DINO +0.0612 比 O − F 还大。
   - 报告附**逐 run 表**(6 对 + 2 个 base),注明 **can s7 F 是离群 run**(F 11 / 25 丢,未剔除),去掉后 **−1.6 pp**。
3. 观察员 05:1x 三条:24 GB 独立;14× 标 "vs whole-step yield"(海报不出现实测段首字秒数);B 54.8 GiB 只在报告 / 海报 Limitations,结果卡不写"纯计算"。

## 还剩 / 下一班
- **海报 PDF 没编**:请 lead 队列空时跑 `poster/build.sh`;Result 1 表 + 小字有增行,查版面 / 出框。
- **用户最终动机措辞**仍未定(现按观察员 03:5x);定了改 `results/report/README.md` 摘要、根 `README.md` 动机段、`poster/poster.typ` Problem、`poster/SOURCES.md`。
- `REPRODUCE.md` 的 `speed_table` / `fig_speed` 在 11-26 改版后仍未重跑(h200);`workflow_section.md` 和 `attn_bwd_quality.json` 不在 h200 复现。
- 画质原始:`inkling/work/K4h/score/*/scores.json`;生成 `benchmark/attn_bwd_quality.py`(分支 `k4h/attn-bwd-quality`)。

## 注意
- 没占 GPU,队列只读 / 没动;没渲染,没跑 pytest。
- `results/attn_bwd_quality.json` 是 cherry-pick,内容逐字节一致。
- #1:workflow 帖 7189888724;画质 commit 帖见本轮之后。

---

# DPh — 报告 / 海报同步(M5),11-26 01:51–04:4x

**结论**:报告和海报已按 11-26 口径改完,推在分支 `m5-final-1126`(基于 origin/main `86eebb5`,8 个 commit,**未合 main**);还剩 4 个 TBD:workflow 倍数、Q 臂占比、注意力反向画质格、用户最终动机措辞。没重测、没改已有 JSON 的数、没编海报 PDF。

## 分支 / commit
- worktree `/Users/Shared/dev/scratch/tt_DPh`,分支 `m5-final-1126`。
- `c2734c4` 头条 + 注意力行 + 口径 + 动机初版;`3da08ef` 时间窗;`5af32dd` 动机去掉 ~30%;`9ee8295` 海报短标签;`5f6982e` 镜像交错标注;`76a4ced` 真实停顿动机;`a4c76b5` SOURCES 峰值;`4c29511` workflow 指向 v6。
- #1 帖:7186576414(主清单)、7186848835(动机)、7187280737(真实停顿)。

## 已改(数都实测,除非标估算)
1. **头条 = 倒序消融 S J F F J S**(`results/abl60.json`,新增;代码 `2cf7198`):S/F **1.6993**(配对 1.7093 / 1.6893;稳态 1.7046;等频 1.7399,估算),S/J **1.2275**,J/F **1.3844**(含只能并进 int8 的胶水);峰值 19.927 / 17.316 / 13.736 GB;每臂 2 段(种子 0 / 1),镜像交错;原始 `inkling/work/K4/abl/{out,loss}`。报告速度节 §1.1 + 结论 + §3 / §5 / §6;README / 海报 / SOURCES 同步。
2. **旧阶梯 S I F C C F I S**(1.6758 / S/I 1.1606 / I/F 1.4439)整块移到报告附录 B,只作复测;正文旧引用全改成指针。
3. **注意力反向 F O O F 附加行**(`results/k4_own_attn_bwd_full.json`,代码 `dd4a7d2`):F/O **1.0562**(配对 1.0522 / 1.0602;稳态 1.0666;等频 1.0758,估算),写成 **F 上的增量**、不累计;原始 `inkling/work/K4/full/out`。
4. **W8A8G8** → "trains natively in int8 (W8A8G8)" / "原生 int8 训练(W8A8G8)"。
5. **头条 3 数**:1.70× / 14× / workflow TBD;24 GB 副标。14× 出处 `results/preempt_naive_48gb.json` 热 10% **14.08** [12.96–15.27],条件:48 GB、block 对整步、热、10% 到达、每格 3 次(实测)。
6. **动机**(观察员 03:5x):用户停顿 p50 **136 s**(2,653 个真实间隔 / 472 会话,>30 min 剔除;实测,只读时间戳);v6 脚本 30 s 落在 p10–p25。
7. 代码:`benchmark/summarize_ladder.py` 加 `SJFFJS`(旧 `ladder60` 重算逐字段不变);`speed_table.py` / `report_figures.py` 改读 abl60;`speed_tables.md` / `speed_bars.png` 重新生成;yapf / pylint 过。

## 还剩的 TBD(下一班 DPi 填;只改文字 / JSON,别重测)
| 项 | 填什么 | 改哪里 |
|---|---|---|
| workflow 倍数 | v6 B/P/Q 实测(lead 给数);次数照实写 | `results/report/README.md:6`;`README.md:17`;`poster/poster.typ:72-74`;`poster/SOURCES.md:14` |
| Q 臂占比 | Q agent 段 LLM 占比,含 5×30 s 脚本停顿 + 不含停顿两行(观察员 03:2x / 03:5x);B/P/Q 次数 | `results/report/README.md:5`;`README.md:20`;`poster/poster.typ:88-91`;`poster/SOURCES.md`(加行) |
| 注意力反向画质 | K4h 的 DINO / CLIP-I / CLIP-T(O 对 F),直接填,不加"未验证" | `results/report/speed_section.md:19、76、80`;`poster/poster.typ:236、246-247`;`poster/SOURCES.md:72` |
| 动机最终措辞 | 用户定稿后按观察员 03:5x 的片子句改写 | `results/report/README.md:5`;`README.md:20`;`poster/poster.typ:88-91`;`poster/SOURCES.md:15` |
| 海报 PDF | 队列空后 `poster/build.sh`;这次 Result 1 多一行表 + 小字,查页高 / 出框 | — |
| 复现 | `reproduce_report.sh` 的 `speed_table` / `fig_speed` 在 11-26 版后未重跑(REPRODUCE.md 已标) | h200 |

## 注意
- `results/abl60.json` 是新增;已有 JSON 一个数没改。
- 分支未合 main;lead 复核后决定合入。海报源在分支上。
- 没占 GPU,队列只读。计时期间没渲染 / 跑 pytest。

---

# DP — dpsk 收尾者(M5),16:07–16:45
16:45 收:demo v5 实测 4/4 全过(t1_S/t2_F/t3_F/t4_S,rc=0,over=0,steps 500,ack 中位 S≈0.9 / F≈0.22 s),两对 S/F:workflow 1.443× / 1.268×,LoRA 训完 1.486× / 1.287×;timeline 与 summary 在 /Users/Shared/dev/scratch/inkling/work/K1/v5/take/,已发 DBg 两对的目录/数字。
16:44 K2g 复核(verify_demo_take.py)与 K1g summary 三个数完全一致:…/M5/demo/v5_check_t1S_t2F.txt、v5_check_t3F_t4S.txt(路径已发 M5LEAD7)。
无 fail 项,未排新项、未动别人的队列项。

## 收班(18:2x)
- 终版路径:v5 take /summary:`/Users/Shared/dev/scratch/inkling/work/K1/v5/take/{t1_S,t2_F,t3_F,t4_S}/timeline.json` + `summary_v5.json`;复核 `…/M5/demo/v5_check_t1S_t2F.txt`、`v5_check_t3F_t4S.txt`(JSON `v5_check_t1S_t2F_t3F_t4S.json`);K4 消融汇总 `…/M5/demo/abl_check.txt`(6/6 done,S/J 1.228×、J/F 1.384×、S/F 1.699×)。
- 渲染命令:`cd /Users/Shared/dev/scratch/inkling/work/M5/demo && T=…/K1/v5/take && python3 tools/report_v5.py $T/<take> && python3 tools/summary_v5.py $T/summary_v5.json $T/t1_S $T/t2_F $T/t3_F $T/t4_S`;复核 `cd tinytune && …/W4/venv_mflux/bin/python -I benchmark/verify_demo_take.py --out … $T/t1_S $T/t2_F $T/t3_F $T/t4_S`。
- 未做:消融只汇总 out/*.json(loss CSV 不在脚本输入);#3 follow-up 未发(仅交 M5LEAD7);DP 无其它挂起项。
