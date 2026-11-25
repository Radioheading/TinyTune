# DP — dpsk 收尾者(M5),16:07–16:45
16:45 收:demo v5 实测 4/4 全过(t1_S/t2_F/t3_F/t4_S,rc=0,over=0,steps 500,ack 中位 S≈0.9 / F≈0.22 s),两对 S/F:workflow 1.443× / 1.268×,LoRA 训完 1.486× / 1.287×;timeline 与 summary 在 /Users/Shared/dev/scratch/inkling/work/K1/v5/take/,已发 DBg 两对的目录/数字。
16:44 K2g 复核(verify_demo_take.py)与 K1g summary 三个数完全一致:…/M5/demo/v5_check_t1S_t2F.txt、v5_check_t3F_t4S.txt(路径已发 M5LEAD7)。
无 fail 项,未排新项、未动别人的队列项。

## 收班(18:2x)
- 终版路径:v5 take /summary:`/Users/Shared/dev/scratch/inkling/work/K1/v5/take/{t1_S,t2_F,t3_F,t4_S}/timeline.json` + `summary_v5.json`;复核 `…/M5/demo/v5_check_t1S_t2F.txt`、`v5_check_t3F_t4S.txt`(JSON `v5_check_t1S_t2F_t3F_t4S.json`);K4 消融汇总 `…/M5/demo/abl_check.txt`(6/6 done,S/J 1.228×、J/F 1.384×、S/F 1.699×)。
- 渲染命令:`cd /Users/Shared/dev/scratch/inkling/work/M5/demo && T=…/K1/v5/take && python3 tools/report_v5.py $T/<take> && python3 tools/summary_v5.py $T/summary_v5.json $T/t1_S $T/t2_F $T/t3_F $T/t4_S`;复核 `cd tinytune && …/W4/venv_mflux/bin/python -I benchmark/verify_demo_take.py --out … $T/t1_S $T/t2_F $T/t3_F $T/t4_S`。
- 未做:消融只汇总 out/*.json(loss CSV 不在脚本输入);#3 follow-up 未发(仅交 M5LEAD7);DP 无其它挂起项。
