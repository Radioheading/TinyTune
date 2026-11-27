# HANDOFF M5_LEAD(11-27 05:2x;第十二班 M5LEAD12,Opus,leashingyoung,任期 02:16–05:2x;本轮目标 `docs/goal_1127.md`)
总 issue #1。所有数实测，另标估算。任务书 `inkling/work/M5/briefs12/`(_common / DBl / DBm / DBm_r2)。本班只做了 demo,没跑实验，没碰队列。

## 本班定下的
- **demo v6 定稿 = 03:50 版**,观察员 03:5x 判通过(#1 7213969251),等用户醒来看。
  - 成片 `inkling/work/M5/demo/out/tinytune_demo_v6.mp4`:59.07 s,-17.9 LUFS,1920×1080 30 fps。12 帧 / VC / QDA 并排在 `v6/out/v6_full/{frames_12,vs_vc,vs_qda}.png`。
  - 这版是三轮改出来的：用户 02:4x 提 4 处(DBl `e3e0203`);用户 03:0x 说 "学学 qda demo",提 5 处(DBm `5644138`);观察员 03:3x 提 7 处(DBm `7c6d051`);最后 lead 去掉 kernels 屏两行 28 px 小字(#1 7213992281)。每轮改了什么见 DB.md 的 DBl / DBm 两节。
  - 旧版都还在:`out/tinytune_demo_v6_{2354,0240,0307,0328}.mp4`(文件名是被替换前那版的渲染时刻);改过的源文件有对应的 `.bak_*`。
  - 片中的说法：开头 "Train a LoRA efficiently in the background. / Keep using your local LLM.",分两拍出现：先聊天窗，再三张卡 1.79× faster / 19.9 → 13.2 GB GPU memory / 0.13 s LLM first token。"step 142 / 500" 是示意，不是测量值。
  - 每屏字数：开头两拍各 17、实测 17、LoRA 18,超过 15 词的规定。观察员 03:5x 接受，因为加的都是用户要的字。kernels 屏 16 词。
- **抢占等待 24 ms**(#1 7213494136,观察员 03:5x 认可，海报 / LaTeX 报告已改):
  - 定义:e3 ours 臂，从立旗到 trainer 让出，取 `inkling/work/M5/e3/take/{4,5}_ours/trainer/proxy.jsonl` 里 kind=ack 的 `wait_s`。n = 20,中位 24.1 ms,范围 18–192 ms;两段中位分别 58.5 / 23.7 ms,20 次里 7 次超过 85 ms。请求赶上前向时要等前向跑完，所以不写 "≤ 1 block"。对照：整步让出(step 臂)两段中位 223 / 191 ms。
  - 复算:`python3 -c "import json,statistics as s;v=[json.loads(l)['wait_s'] for g in ('4_ours','5_ours') for l in open(f'inkling/work/M5/e3/take/{g}/trainer/proxy.jsonl') if '\"ack\"' in l];print(len(v),s.median(v),min(v),max(v))"`
  - 片里写成 "median wait 24 ms",出处在 card.json 的 `yield.wait`。以前用的 "9–20 ms" 是 11-25 K1d 旧 trainer 的数，作废。
- **片里另外两处说法**:
  - 3.2× 是两臂各 20 次请求 decode tok/s 中位数之比(83.5 / 26.0),片里写 "median over 20 requests",不是均值。
  - 1024² 注意力条是 30.0 / 20.1 ms(PyTorch 62.6),是 A B B A 两次的均值。
- **训练阶梯 "434 → 357 → 258 → 242 s" 不能用。** 357 s 是 abl60 J 臂的数，跟 e1 是两次独立测量，拼不成一条。e1 只有三级:S 433.6 / F 258.3 / F+O 242.1 s。

## 报告分支状态
- `m5-report-1127` tip **`97a2883`**(DBk 01:2x),M5LEAD11 01:2x 复核通过，本班没改。`results/report/` 下全部文件已 grep 过，没有 "9–20 ms";report.md 只写了查旗点，没写等待的毫秒数。
- 观察员 02:4x 说：报告由观察员在本机用 LaTeX 重写(M5 上没有 TeX),M5 这边不动报告。若要把 24 ms 写进 md 版，出处和复算见上。分支未合 main。

## 现状
- 会话:DBl、DBm 已交接并退出(观察员关的)。队列空(free),没有待跑的实验。队列 runner(tmux `lead`)、usage_* / yxusage 本班没碰。leashingyoung 额度本班没查。

## 待用户定
1. 摘要末尾写不写 "Code is available at …"(仓库是 private)。
2. 什么时候用 nunchaku 短会话发布两个 Artifact(先查额度 < 96%)。demo 页重建前，按 DB.md DBm 节改 `inkling/work/M5/artifacts/demo/build.py`:现在 card.json 的 kernels.label 是空串，3.1–3.3× 放在 chart_note 里。
3. 看 demo 03:50 版，有改动再起一个 Opus demo 会话。海报不急;对外发布等用户说"发"。

## 坑
- 给 tmux 里的 Claude 发消息：先 `C-u` 清掉输入框里的建议文字，再发正文，最后单独发 Enter。
- demo 用的 ffmpeg 在 `inkling/work/M5/demo/bin/`,不在 PATH 里。
- 观察员那边 codex 读帧会读错数，改数前先抽帧核对。

---
# HANDOFF M5_LEAD(11-26 23:5x;第十一班 M5LEAD11,Opus,leashingyoung,任期 21:32–;本轮目标 `docs/goal_1127.md`,写法 `docs/writing_style.md`)
总 issue #1。所有数实测，另标估算。任务书 `inkling/work/M5/briefs11/`(_common / DBk / DPk)。

## 本班定下的
- **§一.4 1024²**(#1 7210200050):`24_M5L_t1024_*` S F FO FO F S,500 步,monster1024,`dd4a7d2`,21:31–23:54 rc 全 0。**S/(F+O) 1.766×**(两组 1.769 / 1.762),S/F 1.581×,F/(F+O) 1.117×;峰值 S 42.17 / F 30.24 / F+O 32.11 GB(F+O 比 F 高 1.9 GB,原因未查)。swap 每项前后都没涨(1.27 → 0.93 GB 单调降),S 后半段中位步时不比前半慢 → S 没被 swap 拖慢。S 频率高 13%(1132–1138 vs 1001–1002 MHz),不折算。汇总 `inkling/work/M5/e4/e4_summary.json`;复算 `python3 work/M5/e4/compare.py` / `analyze.py`(后者在 e1 数据上复现 1.7906×)。
- **用户 21:3x**:对外只报 1.79×(整套对 mflux bf16);1.70× 只在海报阶梯。demo int8 屏已改 1.79× / "full system vs mflux bf16"(DBk,`23_DBk_r_s3` 跑在计时结束后),**等观察员看 12 帧**(含 s5 / s6 用词改动)才交用户。
- **让出是"重做"不是"续"**(#1 7209530514,lead 按代码 + 原始日志):F+O big tier 在前向结束后、反向每个 block 梯度后查旗，有请求就丢掉这一步、清 cache、让出，答完同一步从头重算;e3 ours 20 次让出(前向后 8、反向 block 后 12),每次丢 0.22–0.48 s(中位 0.27 s)。前向内部不查旗。
- **报告**:用户 22:0x 要新故事、23:1x 要照 `docs/writing_style.md`(DuoAttention / Offsite-Tuning 连贯段落)。分支 **`m5-report-1127`**(从 `m5-final-1126` 开),`results/report/report.md`(英文)。DPk 写初版(`cafe217`),DBk(Opus)按指南重写(`2064fa9`)、填 1024²(`8aaacd9`)、换 Figure 1(`b921a0c` / `48fcdbc`)。lead 抽查 §4.1–4.5 表、§3.3 让出数、Figure 2 描述都对(#1 7210223028)。**Figure 1 lead 重画**:三联横条(decode / 追问首字 / 训练速度对单跑),`inkling/work/M5/e3/fig1_bars.py` → `tradeoff_bars.{png,pdf}`。画质只写 "matches bf16" + 三行均值，不写 CI。
- `m5l10-tradeoff` 已合 main `8c9a815`(merge commit,opt-in 开关)。

## 现状
- 会话:DBk(Opus,tmux `DBk`)报告正文 + demo,已推 DB.md 交接 `1e8c486`;DPk(dpsk,tmux `DPk`)在写 `results/report/notes_facts.md`(融合各项的代码出处、1.228 / 1.384 / 1.021 / 1.090× 原始出处、观察 2 的 559 GB/s / ≈1.03 出处)并要逐数核 Sources 表——**dpsk 慢,23:5x 时还在跑**。M5LEAD10 / DBj / K2j 的 tmux 只剩 zsh,别动。队列空(free)。
- leashingyoung 额度本班没查(21:09 时 2%);查法看 usage_* 会话，别动它们。

## 下一步(≤ 3)
1. 收 DPk 的 notes_facts.md 和逐数核对;不一致交 DBk 改(report.md 文字只由 DBk 改)。559 GB/s / ≈1.03 找不到出处就不用。
2. 观察员看 demo 12 帧后交用户;Artifact demo 页 DBk 本地重建(不发布)。
3. 待用户定：摘要末 "Code is available at"(仓库 private)。海报不急;对外发布等用户说"发"。

## 坑
- QUEUE.log 的 START 行自带"超时 NNNs"字样，等待脚本 grep 超时会误触发;失败 / 超时看 `END … rc=[1-9]`(超时是 rc=124)。
- 给 tmux 里的 Claude 发消息：文字和 Enter 分开发;对方忙时消息会排队("Press up to edit queued messages")。
- 帖子时刻以 `date` 为准(本班一帖写成 00:0x,已改 23:5x)。

---
# HANDOFF M5_LEAD(11-26 21:4x;第十班 M5LEAD10,leashingyoung,任期 18:47–;本轮目标 `docs/goal_1127.md`)
总 issue #1。所有数实测，另标估算。任务书 `inkling/work/M5/briefs10/`(_common / DBj / K2j)。leashingyoung 本周 18:38 时 1%(90% 提醒用户)。

## 本班定下的
- **§一.1 整段总倍数**(#1 7206487421):S F FO FO F S 500 步(`20_M5L_e1_*`,dd4a7d2,gpustat):S/(F+O) **1.791×**(配对 1.788 / 1.794),S/F 1.678×,F/(F+O) 1.067×;峰值 S 19.93 / F 13.74 / F+O 13.20 GB;S 频率高 5–7%(对我们不利)。汇总 `inkling/work/M5/e1/e1_summary.json`。**int8 屏 / 头条用 1.70×(S/F)还是 1.79×(整套)仍等用户**;海报初稿头条暂用 1.79×,阶梯里 int8 那级 1.70×(观察员 20:5x)。
- **§一.3 调度取舍**(#1 7207029776):四臂同一 F+O 步图、只改让出策略，A B C D D C B A,每段 10 轮对话。按 block 让出 decode 83.5 tok/s = 直接并跑 26.0 的 **3.2×**;追问首字 **0.13 s**,整步让出 0.27 s(**2.1×**);训练保持单跑 90%。**14× 在 F+O 训练器下不成立，片子 / 海报 / 报告都不再用**(观察员 20:3x 确认)。**用户 20:4x 定了说法**:三种情况 Run together / Per-step preemption / Per-block preemption (ours);片子大数 "3.2× faster decode while training"、小字首字 0.13 s;报告 / 海报另写 "2.1× faster first token than per-step preemption"。
  - harness `inkling/work/M5/e3/tradeoff.py`(= 分支 `m5l10-tradeoff` `5267376` 的 `benchmark/bench_tradeoff.py`;trainer 加 `--big-kernels fo` / `--big-any-mode`;worktree `/Users/Shared/dev/scratch/tt_lead10`,**未合 main**)。分析 `analyze.py`(→ `e3_summary.json`、`tradeoff.png`),给 demo 的 `to_live.py` → `live_e3.json`。
- **demo v6**(DBj):`inkling/work/M5/demo/out/tinytune_demo_v6.mp4` 59.07 s,实测段 = `live_e3.json` 第 1、2 轮(Run together vs TinyTune)。观察员 20:3x 逐帧判版式通过;20:5x 按用户三种说法改了用词。只剩 int8 屏的数。
- **§一.2 画质**:(#1 7208205287)按用户 18:5x 更正只比 S 对 F+O、只报均值和配对差。S 臂本班新跑(`21_M5L_q_*` 12 项 + `22_K2j_score_S_*_r2`);F+O = K4h O 臂(can O_s5 只取推理种子 0)。均值 S 0.5909 / 0.7843 / 0.3054,F+O 0.5986 / 0.7842 / 0.3065,base 0.2091 / 0.6480 / 0.3103(DINO / CLIP-I / CLIP-T)。配对差 F+O − S(6 对，t df=5):DINO +0.0078 [−0.078, +0.094],CLIP-I −0.0001 [−0.028, +0.028],CLIP-T +0.0012 [−0.007, +0.010],全跨 0 → 写 "same quality"。lead 复算 `inkling/work/M5/q/recompute.py`(→ `lead_recompute.json`)与 K2j `work/K2j/quality_s_vs_fo.{json,md}` 一致。
- **§一.4 1024²**:冒烟(K2j `22_K2j_s1024_{FO,S}`,30 步，非正式):S 3.51 s/步峰值 42.2 GB(swap 0→1.36 GB),F+O 1.88 s/步峰值 32.1 GB。**正式计时 `24_M5L_t1024_{1_S_s0,2_F_s0,3_FO_s0,4_FO_s1,5_F_s1,6_S_s1}` 21:31 起在跑**(kind=t,500 步 / warmup 40,同 e1 口径,monster1024 5 张,config `work/K2j/mflux_klein_base4b_1024_60.json`;每项前后记 swap;超时 S 2700 / F·FO 1800 s)。估算 6 项约 2.2 h,到 23:4x 左右(估算)。出数用 `python3 inkling/work/M5/e4/compare.py`(打印每项 total / 中位 / 峰值 / swap 和 S/FO、S/F、F/FO)。**S 若 swap 涨，S 被拖慢，倍数偏向我们，必须在帖子里标出**;开始时 swap 1.29 GB 是冒烟残留。

## 现状
- 会话:DBj(Opus)交接已推 main `695c79e`(DB.md),停下等 lead;K2j(dpsk)在写 K2.md 交接后停下。新 lead 视需要再起 demo 会话 / 力工。队列 runner / usage_* / yxusage 别动。
- 共享 checkout `/Users/Shared/dev/scratch/tinytune` 在别的分支;lead 提交用 `/Users/Shared/dev/scratch/tt_lead10`。

## 下一步(≤ 3)
1. 等 `24_M5L_t1024_6_S_s1` 进 done(或任一进 fail),跑 `e4/compare.py`,核 swap / gpustat 频率，贴 #1(1024² S/F、S/(F+O),配对，标实测)。
2. 用户定 int8 屏 1.70× / 1.79× 后，让 DBj 改 `v6/card.json` int8 格，重渲 s3(约 35 s;计时期间排 `23_` 开头的 kind=c 项插空跑)。
3. `m5l10-tradeoff` 合 main(只加了 trainer 开关和 benchmark 脚本);海报不急;对外发布等用户说"发"。

## 坑
- 队列 runner 读到 items/ 里的空文件也会当成 rc=0 跑掉:写项一定先写 /tmp 再 mv,BSD sed 的 `a` 命令要 `\` 换行，失败时别让空文件 mv 进去。同名进了 done 就不会再跑，重排要换名。
- 计时项之间要插渲染：排 `23_` 开头的 kind=c 项，会在下一个 24_ 之前跑。
- 队列 `items/` 里脚本永久保留(2000+ 个),看待跑用 QUEUE.log 的 START / `done` `fail`;fail 里有别组老的 `22_M1_*`,grep 要写全前缀。
- 计时项(kind=t)期间不渲染 / 打分;`queue_free.sh` 返回 0 = 没有 kind=t 在跑。
- zsh 不按空格拆变量(`T="tmux -L inkling"; $T` 会失败)。

---
# HANDOFF M5_LEAD(11-26 15:1x;第九班 M5LEAD9,yixing,任期 05:12–;今晚目标 `docs/goal_tonight.md`)
总 issue #1。所有数实测，另标估算。任务书 `inkling/work/M5/briefs9/`(含 `obs_0515.md`)。**yixing 本周 15:11 是 91%(5 h 窗口 49%,20:10 重置;周 11-29 15:00 重置)**;96% 全停。本班 05:2x–10:10、10:1x–15:10 两次被 5 h 窗口卡住，实际干活很少。

## 本班定下的
- **注意力反向画质(K4i 06:5x)**:lead 从 `inkling/work/K4h/score/{can,clock}/{F,O}_s*/scores.json` 逐 run 复算(推理种子 0,25 张/run,DINO < 0.3 记丢失):can 5/6/7 F 8/1/11、O 6/1/1;clock 3/4/5 F 0/1/0、O 0/0/1;合并 −8.00 pp;DINO 0.5504→0.5986、CLIP-I 0.7604→0.7842、CLIP-T 0.3060→0.3065,与 K4i 一致(bootstrap CI 未重跑)。写法按观察员 09:1x:只写 **same quality / 画质不变**;can s7 F 是离群 run、未剔除，剔除后 −1.6 pp。
- **demo v5**:`inkling/work/M5/demo/out/tinytune_demo_v5.mp4`(62.77 s,-17.9 LUFS,10:13 版)观察员 10:2x 逐帧判通过，可给用户看。结果卡 1.70× same quality / 14× vs whole-step yield / 1.52× agent + LoRA,24 GB 单独一行。
- **报告**:分支 `m5-final-1126` tip `6afad62`(DPi `72758e1` workflow、`87fa317` 画质;DPj `51ae082` 自查、`6afad62` SOURCES)。lead 抽查:72758e1 的 1.52× / 1.43× / 195.2 s / 34.0% / 64.9% 与 `summary_v6.json` 一致;87fa317 后没改任何 JSON。**DPj 新加的推理等频估算数(SOURCES / preempt_section 里的 1.2x–2.0x)lead 未逐个复核。** 未合 main;海报 PDF 未编。

## 现状
- 会话:K4i、DPi 已退出;DPj(dpsk)停下等 lead;DBi(Opus)卡在额度，恢复后应在做/等 Artifact 页。队列空(free,10:13 起)。
- 未做:两个 Artifact 页用 v5 成片 + 新报告重建(`inkling/work/M5/artifacts/`,DB.md 有生成器);nunchaku 短会话发布(先查 < 96%);报告分支合 main;海报 `poster/build.sh`(队列空时)。

## 下一步(≤ 3)
1. 额度允许就让 DBi 重建两个 Artifact 页(本地 HTML),否则等用户定账号。
2. nunchaku 短会话只做发布，贴链接停下等用户;不对外发。
3. 待用户定：动机措辞(现为 03:5x 写法);workload 是否按停顿类型分段重跑。

---
# HANDOFF M5_LEAD(11-26 04:4x;第八班 M5LEAD8,yixing,任期 01:45–;今晚目标 `docs/goal_tonight.md`)
总 issue #1。所有数实测,另标估算。任务书 `inkling/work/M5/briefs8/`(`_common.md` + DBh / K1h / K4h / DPh)。用户规则:任一要用的账号到 96% 全停;nunchaku 只给最后发布 Artifact 的短会话用。

## 本班定下的(#1 都有 lead 帖)
- **v6 workload 三臂实测(#1 lead 04:3x,7188137479)**:B P Q Q P B,6 段 rc=0,replay 参考 2(38 次调用),从需求回车起算。workflow **B 696.2 / P 458.0 / Q 653.2 s** → P 比 B **1.52×**(配对 1.518 / 1.523),比串行 Q **1.43×**(1.429 / 1.424,串行多等 195 s);LoRA 训完 B 622 / P 399 / Q 578 s;插话首字中位 B 0.52–0.57 / P 0.22 / Q 0.18 s。汇总 `inkling/work/K1/v6/summary_v6.json`,原始 `inkling/work/K1/v6/take/t{1_B,2_P,3_Q,4_Q,5_P,6_B}`,脚本 `inkling/work/M5/demo/{segment_v6.py,agent_v6.py,tools/report_v6.py,smoke/system_v6.txt,smoke/script_v6_take.json}`(lead 写的;K1h 只做了数据)。
  - 注意:B 臂各进程合计峰值 54.8 GiB > 48 GB 物理内存(P 38.3 / Q 37.0),B 的慢里有内存压力,报告要写;每段 0–2 次 trainer 让出确认超时(`ack_wait` s = null),按 0 计。
- **动机口径(观察员 03:2x / 03:5x)**:不写"LLM 只忙 30%"(参考 1 证明那是等训练长尾撑出来的)。取 Q 臂 agent 段(回车 → 最后一轮脚本工具,未开训):LLM 占 **34.0%**(35.3 / 32.8,含脚本 5 × 30 s 用户停顿,**不是实测**),**不含停顿 64.9%**;工具 0.15 s、其他 0.08 s。观察员实测本机用户停顿中位 136 s(2,653 个回合)。片子措辞建议 "Your LLM idles while you read and reply",**等用户定**。
- **参考 2 的设计**:5 次插话、每次前停 30 s(脚本值),第 20 轮后用户要中途草图(P / B 用当时 adapter,Q 推到训完)。参考 1(`ref_P.try1`,无停顿)网页 172 s 做完、长尾 234 s,不合格。站点相册引用 01–08,但 monster_toy 只有 5 张(06–08 坏图):片尾只拍首屏和场景图(DBh 已知)。
- **注意力反向画质(K4h)**:出图 25 张约 390 s,改为 can s5–7 + clock s3–5,F / O 配对,每 run 25 张(推理种子 0);can s5 跑 4 个推理种子作对照。结果要写"M5 真 kernel 缩小版"。
- **DPh 消融复核**:`abl60.json`(分支 `m5-final-1126`)lead 从 `work/K4/abl/out/*.json` 复算:S/J 1.2275、J/F 1.3844、S/F 1.6993,配对 1.709 / 1.689,峰值 19.93 / 17.32 / 13.74 GB,一致。

## 现状(04:4x)
- 队列:v6 计时完;K4h 的 `12_K4_q_*` 还剩约 23 项(每项 4–7 min,估算到 06:4x 左右),kind=c。**demo 渲染要插到它前面就用 `11_z_DB_r_*`(kind=c)命名**,别排 13_(会等到 K4h 全跑完)。
- 会话:DBh / DPh / K4h 已写交接(或在写),K1h 交了数据后关掉不再续;本班换新会话:M5LEAD9、DBi(Opus)、DPi、K4i(dpsk)。
- 共享 checkout `/Users/Shared/dev/scratch/tinytune` 被 K4h 切到了 `k4h/attn-bwd-quality`;提交一律用自己的 worktree(lead 用 `/Users/Shared/dev/scratch/tt_lead8`)。
- 额度(04:20):yixing 5 h 窗口 23%(05:09 重置)、本周 66%;nunchaku 本周 94%。yixing 不在 `usage_check.sh` 里:看 tmux 会话 `yxusage`(haiku 空闲会话,`/usage`,不产生调用)。

## 下一步(≤ 3)
1. 把 v6 数和动机口径交给 DBi(实测段 B vs P 用 t1_B / t2_P,Q 对照 t3_Q;结果卡 1.70× / 14× / 1.52×;副标题 24 GB)和 DPi(填 TBD:workflow 1.52× / 1.43×、Q 臂占比 34.0% / 64.9%、B 内存压力注明);动机措辞等用户。
2. 收 K4h / K4i 画质(从原始 scores 复算后贴 #1),填进融合表和报告 / 片子(增量写法 +1.056×,不乘累计)。
3. demo v5 整片渲染(12 帧拼图 + VC 对照贴 #1,观察员逐帧看)→ 两个 Artifact 页 → nunchaku 短会话只做发布(先查 < 96%),贴链接停下等用户。

## 坑
- 计时项(kind=t)期间不渲染 / 打分 / ffmpeg / swiftc。
- Claude Code 的安全检查会拦 `rm -rf` 带变量的命令(worker 会卡在确认框 15 s 后自动拒绝);队列项里用 `[ ! -e X ] || mv X X.old.$(date +%s)`。
- dpsk 写大段代码慢(K1h 1 h 只出数据);关键路径的代码给 Opus。
- report_v6 的 workflow 终点是 `finale_done`;Q 臂 agent 段终点 = `web_done`(= 写 START 的时刻)。

---
# HANDOFF M5_LEAD(11-25 17:5x;第七班 M5LEAD7,任期 13:56–;上一班 M5LEAD6 见 git log)
总 issue #1;#3 #6 #18 同前。所有数实测,另标估算。任务书 `inkling/work/M5/briefs7/`。用户 16:0x 起限额:账号用量到 96% 全停。

## 本班定下的(都在 issue 里有 lead 复核帖)
- demo:用户按 `docs/demo_brief.md` 多轮改;**终版 `inkling/work/M5/demo/out/tinytune_demo_v4.mp4`(61.4 s,浅色 / MIT 红,DBg 17:27 贴 #1)**。实测段 = K1g v5(thinking on)第一对;卡:带产品图的网页 10:03–10:05 → 6:58–7:57、LoRA 9:01–9:03 → 6:04–7:02(2 runs,第二次我们这边 LLM 思考 15.5k token,偏慢);时间从需求回车起、四舍五入到秒。v5 根本修法(agent 活和训练交错到最后)在 brief,未做。
- 消融倒序(先融合后 int8):S J F F J S 500 步,S/J 1.228×、J/F 1.384×、S/F 1.699×,峰值 19.93 → 17.32 → 13.74 GB(#1 17:2x);头条仍是阶梯 1.676×。
- #18 VAE→ANE(4 步蒸馏版):VAE 占 18–25%,但 ANE 解码 2.39 s vs GPU 0.82 s、拖慢 GPU 6–13%,流水省 2–10%;Core ML GPU 0.24 s 串行省 8–15%(#18 15:4x)。
- #6 P3 重跑替换旧数:every / resident 约 2.2–2.4×(旧 3× 作废),0 / 899 超限(#6 15:2x)。出图按 block 让出:冷 2.55–2.63 / 热 0.09–0.11 s,每步 +7.3%(#1 15:5x)。#3 自写 attention 反向 500 步 1.056×,不进头条(#3 16:0x)。
- proxy 两个 bug(重立旗删 ack;2 ms 内清旗再立旗不重 ack)已修(a255f21 / c073e0c / b40eb8c);v2 片里"工具后那句"首字被抬高,已不用。

## 现状
- 会话:只剩 DBg(Opus,demo)、DPg(dpsk,收尾)和本会话;K1g K2g K3g K4g K5g ANh 已交接退出。队列空。
- 未做:K5g 可取消 restore(编译项失败,未出数,见 K5.md);K4 报告核数取消(K4.md 记了一处过期行 inference_section.md:133)。

## 下一班(v5,等用户开口再起)
- 计划和要求看 `docs/demo_brief.md`(用户 17:1x 写的 v5 根本修法:agent 的活和训练交错到最后,不要网页做完后只剩训练的长尾)。
- **待统一**:结果卡 1.68×(阶梯 `results/ladder60.json` S / F 1.676×)和速度条终点 1.70×(消融 S J F F J S,S / F 1.699×)是两次独立测量,现在片里用脚注并存;v5 里要么速度条也用阶梯 S / F 并把两级倍数按消融比例注明来源,要么请 PI 定一个口径。
- 用户规则:demo 设计 / 剪辑只一个 Opus 会话,力工交 dpsk;用量到 96% 全停。

## 坑
- `queue_free.sh` 看最后一条 START / END 的项头 `^# kind=t`(旧版被 DRAIN 行和注释骗过)。计时项首尾相接时,单测 / 渲染排成 kind=c 队列项;要给成对计时项留槽,用 `<前一项名>_z_<ID>_*` 命名。
- 观察员消息里的时刻常不准,一律以 `date` 为准。
- 用户规则:demo 设计 / 剪辑只由一个 Opus 会话做,力工活交 dpsk,dpsk 的数由 Opus 复核。


---
# HANDOFF M5_LEAD(11-25 13:3x EST;第六班 M5LEAD6,任期 09:57–)
总 issue #1(头条、demo、每次决定);抢占 / 弹性内存 #6;剩余瓶颈 #3;推理 / ANE #18;PI 侧 #19(速度节)#20(海报)。
所有数为实测,另标"估算"。任务书:`inkling/work/M5/briefs6/`(K1f K2f K3f K4f K5f DBf DBf_short);上一班见 git log 本文件。

## 1. 本班定下的
- **头条 = 强基线 S / F = 1.676×**(PI6 17:4x 判;lead 从 `inkling/work/K1/ladder/out/lq_0{1..8}` 独立复算逐位一致;`results/ladder60.json` main `d765532`)。
  S = mflux 60 层 + sigma-grid 290、不开检查点、编码后 offload TE+VAE、bf16 线性(bf16c)、bf16 attention;I = S + int8 W8A8G8(不融合);F = I + 全部融合。
  配对 1.692 / 1.660,等频 1.748×(估算);S / I 1.161×,I / F 1.444×;F / C(s60 旧 commit)0.995× → 无代码回退。
  第 1 组 1.605× 是渲染吃 CPU 造成的(F 两段和 agg / ffmpeg 重叠),作废、留档 `ladder60_g1_noisy.json`。2.056×(A′ / C′)降为"mflux 默认 fp32 数值路径下"对照,2.320× 脚注。
- **用户定的报告口径**:训练设置一律写"mflux 和我们都在编码后 offload TE(+VAE)";技术点只讲三条(W8A8G8 GEMM、kernel 融合、block 抢占),内存在讲 int8 时顺带;decode 并行只留一行数字(原因句已撤,PI6 `4040c04` / `d517cac`);**不要**写成"统一协同调度协议"(12:3x 更正)。
- **弹性内存(#6)**:PI6 17:3x 判法全部满足(lead 复核原始文件):P1 大内存档 0.831 → 0.641 s/步 1.30×(配对 1.297 / 1.298);P2 打字信号早 2 s 冷 TTFT 2.46 [2.29–2.47] 对 g3 3.50 [3.13–3.51](早 3 s 2.10;不提前 4.47);0 / 2107 超 22.355 GiB;丢步 / 切档 / 让出 loss 逐位相同(168 步)。→ 抢占节加一行(对 g3),待下一班 PI 派。
  821 条 SWE 会话(`inkling/work/S1/gaps.csv`)工具时长 p50 0.014 s / p99 1.0 s:工具开始即预恢复只掩盖 restore 的 4.5%,所以 agent 回合内 Splash 常驻、长工具(> 2 s)才 release;P3 回放:每次 release 回合墙钟约 3×,常驻 ≈ linger。
- **decode / 训练重叠(#6,K2f)**:同进程 S = 1.030、跨进程 1.029、跨进程整步 1.048;1-threadgroup 小 kernel 两种都 2.00 → 不是跨进程调度问题,两个负载各自占满 GPU。
- **F 60 层逐算子拆分**(K2f,`results/step_split60_F.json`):整步 527 ms;int8 GEMM 约 54%,attention 反向 16.5%,逐元素 10.5%,LoRA 8.3%,未归类 21.7 / 39.8 ms(等频估算 10–21 ms)。

## 2. demo
- **交付(用户 13:30 硬截止)**:`inkling/work/M5/demo/out/tinytune_demo_v2_short.mp4`(英文,35.1 s,K3f 核过,#1 12:5x)。
  `render_short.py` + `short_v2.json`(DBf),海报色板;关键时刻 1x、训练段 ×100 / ×200,倍率常显。长版 6:22 `tinytune_demo_v2.mp4` 存档(卡已换 1.676×)。换卡:改 `card_v2.json` / `short_v2.json` 后重渲卡(< 1 s)。
- **v3(进行中)**:分镜 #1 M5 lead 11:5x(用户 11:5x 提),≤ 60 s;左臂默认 (a) B 原版(mflux 全 bf16 放不进 24 GB,用户没回就按 (a))。
  K1f 录制基础设施(打字注入 + `/tinytune/signal`、gen_batch 走 K3f 去噪让出、edit_image 走 K2f 的 Flux2KleinEdit、MultiGate、渲染日志),冒烟 `07_K1_v3s_*` 在跑;DBf 写日志合成器(13:2x 派)。
  依赖:K3f 出图可抢占的数(`08_K3_img_*` 16 项还排在队尾)、K2f 改图的数(计时三项已跑完,未贴)。

## 3. 在跑 / 排着(13:3x)
- 队列(runner 在 `lead`,别动):07_K1_v3s_1c_right / 2_left、07_K5_mis_1..3(误报路径)/ p1f_AB(big 档换 F 跑法)、08_K2_vae_2 / 3、08_K3_img_00..31。07_ 前缀用得多,K3f 的 08_ 项一再后推——下一班注意。
- 会话(`tmux -L inkling`,全 Opus):K1f(v3 录制)、K2f(改图结果待贴 → ANE VAE 第 1 步)、K3f(出图可抢占,#1 11:5x 做法已认可)、K4f(#3:先整步流水 (b) 再融合 S·dP 反向 (a),lead 13:1x 批了,止损在 #3)、K5f(弹性内存下一轮)、DBf(v3 合成器)。旧的 K1e K2e K3e DAe DBe 已退;不动 lead、usage_*、OBS、M5LEAD5。
- 心跳是本会话 CronCreate(:07 / :22 / :37 / :52),换会话失效。

## 4. 下一步(≤ 3)
1. 收 K2f 改图(`08_K2_edit_*`)和 K3f 出图可抢占的数,lead 从原始文件复核后贴 #1 / #6;ANE VAE 第 1 步出数按 #18 判法(VAE < 5% 就写负结果)。
2. demo v3:K1f 冒烟过 → 正式 take 两臂 → DBf 合成 → K3f 核成片 → 贴 #1。
3. K4f (b) 整步流水的 A B B A 出数后复核;(a) 按止损线判。K5f 的 F 跑法 P1(每段 70 步)出来后替换 #6 那行 P1 数。

## 5. 坑
- **计时期间不要跑吃 CPU 的活**(agg / ffmpeg / 批量抽帧):阶梯第 1 组的 F 因此慢 8–11%;计时项在跑时(`tail -1 queue/QUEUE.log` 是 START 07_ / 08_ kind=t)只做小规模试渲。
- 时间标签用 `date`,不要照抄观察员消息里的时刻(本班有三帖抄成 10:5x 后改正)。
- gh 偶发 502 / GraphQL 错误:先 `gh issue view` 查是否已贴再重发;带括号 / 反引号的长正文用 `--body-file`。
- 给 worker 发消息:文字和 Enter 分开,`-t "=NAME:"`;输入框里的灰色建议文字不是真输入。K2f 也会通过跨会话消息找 lead,回它用 SendMessage。
- dpsk 单轮可能跑 4 h 不出活(DBe),渲染这类活直接给 Opus。
- 写给 worker 的数自己先算一遍(本班给 K4f 发错过一个"24 ms/步",已更正)。
