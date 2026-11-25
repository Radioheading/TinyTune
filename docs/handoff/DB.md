# HANDOFF DB(11-25 20:00;M5 抢占 48 GB + 24 GB,issue #5)

## 结论(全部实测;每格 3 次,单跑 6–12 次)
**48 GB(已复核,commit 2ff49d1)**:ours 对 N1′ 冷 TTFT 1.46/1.28/1.12/0.97×(到达 10/40/70/95%),热 14.1/8.9/4.2/1.0×;对 SIGSTOP 打平(N2 还快 5–6%);对裸同跑冷 1.71–1.79×、解码 2.5–3.7×。详见 `results/preempt_naive_48gb.json`。
**24 GB(上限 22.355 GiB,进程树 footprint 0.25 s 采样;512² dog,powermode 2;commit 636a4d6)**
- **P2(ours)**:冷 TTFT **4.42 s**[p90 4.50]、解码 82.3;热 **2.39 s**/97.2;训练损失 5.59/3.38 s;**树 footprint 最大 21.73 GiB,超限 0/328**;swap 2253→2245 MB。
- **B(整步 + 全释放全重载)**:冷 5.27 s、热 3.31 s;训练损失 5.69/3.31 s;预算 20.99 GiB/0。拆分:存 LoRA+优化器 **0.024–0.083 s**,放底座 0.022–0.034 s;读回优化器 0.009–0.016 s,重载底座 0.145–0.486 s。B 比 P2 慢是整步等待,不是存/读状态。
- **A(杀进程 + checkpoint 重启,每 2 步;丢步另计)**:冷 4.49 s、热 2.44 s;训练损失 **7.67/5.25 s**(=杀 + 回答 + 重启 + 丢步);预算 20.61 GiB/0。
- **SIGSTOP**:冷 4.57 s、热 2.35 s;训练损失 5.53/3.47 s;**预算超限 94/325,最大 34.57 GiB**(停住的训练进程不释放);swap 1973→2253 MB(+280 MB),压缩页 22,988→15,886(没被压缩收起)。
- 倍数(P2/B/A/SIGSTOP,冷/热):B/P2 1.19/1.38×(P2 更好);A/P2 1.01/1.02×(TTFT 持平,训练损失 P2 少 2.1/1.9 s);SIGSTOP/P2 1.03/0.98×(TTFT 持平,P2 唯一合规)。
- H1:P2 −6.2/−0.6%(无 >10%);B −34.3/−19.5%、A −33.3/−16.5%(让出后掉频 >10%);SIGSTOP −2.1/−4.1%。
## 数在哪
- 24 GB:`work/DB/runs/{p2b_full,b2_full,a_full,sigstop_full}/{switch.jsonl,trainer/trainer.jsonl,trainer/proxy.jsonl,budget.jsonl,budget_summary.json}`;`*_gpustat.txt`/`*_pmset.txt`/`*_vm_{before,after}.txt`/`*_swap_*`;队列 `queue/{done,log}/05_DB_{1_p2,2_b,3_a,4_sigstop,5_p2b,6_b2}`。
- 48 GB:`work/DB/runs/{full2a,full2b}`、`results/preempt_naive_48gb.json`。
- 分析:`benchmark/analyze_preempt.py`(K1/B3 旧数据对通;H1/混频/预算)。
## 在跑的项(写交接时)
- 我的四项全部 rc=0 结束,**没有 DB 进程在跑**(无 bench_preempt/trainer/splash);队列当时跑别的 worker 的 `05_K2_smooth_cost`。不改别人的项。
## 下一步
- 把 P2/B/A/SIGSTOP 表贴 #5;如需,p2b/b2 结果写进 `results/`(24 GB JSON 尚未提交)。
- A 的 checkpoint 间隔 2 步:丢步数/保存耗时已在 events 里;可试 1 步看丢步 vs 开销。
- SIGSTOP 的 34.57 GiB 超限是 24 GB 下它不可用的直接证据。
## 坑
- `--stash-dir` 为空时**不能传空串**(argparse expected one argument);driver 用 `{stash_arg}` 占位,空时整段省略。
- 预算必须按**整个进程树**求和:Splash 的 `splash` 引擎是 server.py 的子进程,只采 server 会少 ~19 GiB。
- 24 GB 下 solo 之后要再 release 一次 Splash 再起 trainer,否则 trainer 4–10 GB + Splash 19.5 GiB 会 33 GiB 超限(p2_full/b_full 第一版就是这样被作废,已用 p2b/b2 重跑)。
- 到达相位:只用无请求步的中位步长、从上一 step 事件起算;否则散到 0–90%。
- 600 s 项上限:4 臂 × 96 请求必拆项。
