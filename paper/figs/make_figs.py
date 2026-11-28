import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"font.size":9,"mathtext.fontset":"stix",
  "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8,"pdf.fonttype":42})
RED="#8F2034"; GRAY="#B5B5B5"; BLUE="#7FA8C9"; PINK="#D9A0A8"; LRED="#C0505F"
from pathlib import Path
T=str(Path(__file__).resolve().parents[1])+"/"
I=T+"img/"; O=T+"figs/"

# ---------------- Figure 1: teaser ----------------
fig=plt.figure(figsize=(7.0,3.75))
gs=GridSpec(1,6,wspace=0.06,left=0.01,right=0.99,top=0.93,bottom=0.535)
gsb=GridSpec(1,2,wspace=0.30,left=0.095,right=0.99,top=0.44,bottom=0.12)
subs=[("monster","monster toy"),("can","can"),("clock","clock")]
for i,(k,name) in enumerate(subs):
    for j,(arm,lab) in enumerate([("base","No LoRA"),("lora","TinyTune (ours)")]):
        ax=fig.add_subplot(gs[0,2*i+j]); ax.imshow(mpimg.imread(I+f"{k}_{arm}.png")); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(arm=="lora"); s.set_color(RED); s.set_linewidth(2)
        ax.set_xlabel(lab,fontsize=8,color=RED if arm=="lora" else "black",labelpad=2)
        if j==0: ax.set_title(f"\"a sks {name} on the beach\"",fontsize=8.5,loc="left",x=0.25)
# (a) training time
ax=fig.add_subplot(gsb[0,0])
import numpy as np
res=["512²","1024²"]; base=[433.5,1820.1]; ours=[242.1,1030.9]; mb=[19.9,42.2]; mo=[13.2,32.1]
y=np.arange(2)
ax.barh(y+0.2,base,0.38,color=GRAY,edgecolor="black",lw=0.6,label="mflux BF16")
ax.barh(y-0.2,ours,0.38,color=RED,edgecolor="black",lw=0.6,label="TinyTune (ours)")
for k in range(2):
    ax.text(base[k]+20,y[k]+0.2,f"{base[k]:.0f} s",va="center",fontsize=7.5)
    ax.text(ours[k]+20,y[k]-0.2,f"{ours[k]:.0f} s  ({base[k]/ours[k]:.2f}× faster)",va="center",fontsize=7.5,color=RED,fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(res); ax.set_xlim(0,2900); ax.invert_yaxis()
ax.set_xlabel("Training time, 500 steps (s)  ↓"); ax.legend(fontsize=7.5,frameon=False,loc="upper right")
ax.set_title("(a) LoRA training time  ↓",fontsize=9,loc="left")
# (b) LLM decode while training
ax=fig.add_subplot(gsb[0,1])
cases=["Run together","Per-step\npreemption","Per-block\n(ours)"]; dec=[26.0,80.7,83.5]
b=ax.bar(range(3),dec,color=[GRAY,BLUE,RED],edgecolor="black",lw=0.6,width=0.6)
for r,v in zip(b,dec): ax.text(r.get_x()+r.get_width()/2,v+2,f"{v:.0f}",ha="center",fontsize=8)
ax.axhline(106.2,ls=(0,(5,3)),color="#2E7D4F",lw=1.4); ax.text(-0.4,108,"no training: 106 tok/s",fontsize=7.5,color="#2E7D4F")
ax.text(2,48,"3.2×",ha="center",color="white",fontsize=11,fontweight="bold")
ax.text(2,16,"first token\n0.13 s",ha="center",fontsize=7.3,color="white")
ax.set_xticks(range(3)); ax.set_xticklabels(cases,fontsize=8); ax.set_ylim(0,122); ax.set_ylabel("LLM decode (tok/s)  ↑")
ax.set_title("(b) LLM decode while LoRA trains  ↑",fontsize=9,loc="left")
fig.savefig(O+"teaser.pdf"); fig.savefig(O+"teaser.png",dpi=200)

# ---------------- Figure: kernel breakdown ----------------
fig,axs=plt.subplots(1,3,figsize=(7.0,2.2),gridspec_kw={"width_ratios":[1.5,1,1]})
ax=axs[0]
steps=["mflux\nBF16","+ kernel\nfusion","+ int8 &\nLoRA fusion","+ attn.\nbackward"]
sp=[1.00,1.23,1.68,1.79]; cols=[GRAY,PINK,LRED,RED]
b=ax.bar(range(4),sp,color=cols,edgecolor="black",lw=0.6,width=0.62)
for r,v in zip(b,sp): ax.text(r.get_x()+r.get_width()/2,v+0.03,f"{v:.2f}×",ha="center",fontsize=8.5,fontweight="bold",color=RED if v>1 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(steps,fontsize=7.8); ax.set_ylim(0,2.1); ax.set_ylabel("Speedup over mflux BF16  ↑")
ax.set_title("(a) Training speedup, 512×512",fontsize=9,loc="left")
impl=["PyTorch\nMPS","MLX","Ours"]
for ax,d,t in [(axs[1],[7.02,3.71,2.10],"(b) Attn. backward, 512×512"),(axs[2],[62.58,30.01,20.06],"(c) Attn. backward, 1024×1024")]:
    b=ax.bar(range(3),d,color=[GRAY,BLUE,RED],edgecolor="black",lw=0.6,width=0.6)
    for r,v in zip(b,d): ax.text(r.get_x()+r.get_width()/2,v*1.02,f"{v:.1f}",ha="center",va="bottom",fontsize=7.8)
    ax.text(2,d[2]+max(d)*0.16,f"{d[1]/d[2]:.1f}× vs MLX",ha="center",fontsize=8,color=RED,fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(impl,fontsize=8); ax.set_ylim(0,max(d)*1.22); ax.set_title(t,fontsize=9,loc="left")
axs[1].set_ylabel("ms per block  ↓")
fig.tight_layout(w_pad=1.5); fig.savefig(O+"breakdown.pdf"); fig.savefig(O+"breakdown.png",dpi=200)

# ---------------- Figure: qualitative ----------------
prompts=[("02","on the beach"),("06","with a city in the background"),("09","on a purple rug in a forest"),("13","floating on water")]
fig=plt.figure(figsize=(7.0,1.95))
gs=GridSpec(2,9,wspace=0.04,hspace=0.05,left=0.005,right=0.995,top=0.83,bottom=0.01)
for r,(c,ref) in enumerate([("can","can_ref.jpg"),("clock","clock_ref.jpg")]):
    ax=fig.add_subplot(gs[r,0]); ax.imshow(mpimg.imread(I+ref)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    if r==0: ax.set_title("Training photo",fontsize=7.5)
    for q,(p,txt) in enumerate(prompts):
        for a,(arm,lab) in enumerate([("S","BF16"),("O","Ours")]):
            ax=fig.add_subplot(gs[r,1+2*q+a]); ax.imshow(mpimg.imread(I+f"{c}_{arm}_p{p}.png")); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(arm=="O"); s.set_color(RED); s.set_linewidth(1.8)
            if r==0: ax.set_title(lab,fontsize=7.5,color=RED if arm=="O" else "black",pad=2)
        if r==0: fig.text((1+2*q+1)/9*0.99+0.005,0.94,f"\"{txt}\"",ha="center",fontsize=7.5)
fig.savefig(O+"qual.pdf"); fig.savefig(O+"qual.png",dpi=200)
print("ok")
