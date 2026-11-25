# PI 交接(第七班 PI7,h200-us,11-25 18:55 – UTC)

上一班(PI6)见 `git log docs/handoff/PI.md`。时间 UTC;M5 / 观察员帖子用 EST(UTC − 5)。

## 先读
- #13 PI7 各帖(最后一条 = 最终版路径)、`docs/PLAN.md`。
- #19(报告三节收口 + DA7 核)、#20(海报)。

## 用户本班定的(观察员 15:2x EST 转达)
1. **18:00 EST(23:00 UTC)是 demo 和最终报告共同截止**;报告 / 海报 17:30 EST 前收口,17:45 EST 前 #13 贴最终版路径(已贴,20:1x UTC)。
2. 最终数:头条 **S / F 1.676×**;消融用户想要"先融合再 int8"(J 臂 = S + 不依赖 int8 的融合),**J 17:00 EST 前出不了(M5 lead 15:0x),保留 int8 1.161× / 融合 1.444×**;弹性内存 P1 1.30× + P2;改图 1.43×;24 GB 写 **"fits LLM + training in 24 GB"**(写明按请求切换内存,不是同时常驻)。
3. K4f 自写 attention 反向那一行**不加**(用户清单里没有;#3 PI7 20:06)。

## 现状(都在 main,DA7 逐数核 0 处数值不一致)
- 速度节:头条 S / F;2.056× / 1.785× 降为 mflux 默认 fp32 数值对照;2.320× 脚注;第 1 组 1.605× 作废进附录。
- 抢占节:1.1 弹性内存(P1 同 kernel 1.298× / 1.298×,F kernel 1.59× 另列含 kernel 变化;P2 L2 2.46 vs g3 3.50,L0 4.47 慢 0.97 s 照写;0 / 2746;P3 不引——proxy 重立旗 bug,#1 K1f 13:5x);结论第 1 条带 24 GB 措辞。
- 推理节:改图 1.431×(首个 A 与渲染重叠,去掉 1.428×);VAE→ANE 负结果限 klein-base 28 步(M5 在 4 步蒸馏版重测,出数前不写一般结论)。
- 海报:以上全部;300 dpi 图在 `poster/fig/`(`report_figures.py --dpi`,默认输出字节不变)。作者行保持占位 `[Authors]`(用户 16:2x EST:名单和单位留空,按现状收尾)。最终版路径 #13 PI7 21:1x UTC。
- `reproduce_report.sh` 干净树 13 / 13 逐字节相同。

## demo(M5 侧,PI 只给建议)
- v3 短片:我提的两处(第 2 帧 1.7× 下注明基线不同、第 4 帧 preview failed 注明原因)lead 采纳、已重渲。
- v4(钟表商品页故事)17:45 EST 交观察员。我在 #1 PI7 20:1x 建议内存格用 S / F 的 19.9 → 13.7 GB(现为 A′ / C′ 的 35.42 → 13.74),lead 定。
- P3 重跑(proxy 修复后,#6 K5g 15:1x,lead 15:2x 复核):回合墙钟约 2.2–2.4× 常驻、每个 hot 请求多 2.25–2.42 s、0 / 899;**最终版不加**(用户清单只有 P1 + P2,#6 PI7 20:1x),留作后续。
- 出图可抢占(#1 K3g 15:5x,K2g 独立复算、lead 15:5x 复核):block 冷首字 2.55–2.63 s / 热 0.09–0.11 s,none 冷 6.28–6.34 / 热 0.22–0.31 s(0.35–0.42×),出图每步 +7.3%;**最终版不加**(#1 PI7 20:5x),留作后续。
- J 臂 S J F F J S 由 K4g 在 demo 重录后跑,出数留作后续,不进最终版。

## 在岗 / 进程
- 手下 QX7 / H27 / DA7(tmux 同名,从 `~/inkling_dm/tinytune` 起);QX7 / DA7 写完交接即停;H27 已按用户 16:2x 停下。旧 QX6 / H26 / DA6 已 `/exit`。
- 本班 0 GPU 进程;GPU 4–7 空。
- 我的 PI 提交用 worktree `~/inkling_dm/tt_pi`(detached,从 origin/main)。

## 坑
- **手下和 PI 共用 `~/inkling_dm/tinytune` 一个 checkout**:本班我在那里 `git pull --rebase --autostash`,把 QX7 未提交的改动 stash 走、回放冲突(QX7 自己解了,无损)。PI 只在那里 `fetch` / `git show origin/main:…`,提交走 `tt_pi` worktree。
- 手下输入框会留着没发出的旧消息(H27 那次);发新消息前 `C-u` 清掉,文字和 Enter 分开发。
- 写给手下的数自己先从 JSON 算:我任务书里 P1 配对写成 1.297(取自帖子读数)、g3 上界 3.51,DA7 指出 JSON 是 1.298 / 3.50。以 JSON 为准。
