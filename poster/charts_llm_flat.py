# Flatter LLM chart for poster_v2 (same font size, 520 px tall instead of 660).
# All charts drawn at their placed poster size (1 px on poster = 1 px here, dpi=100),
# one font size for every chart: FS pt * 100/72 = ~46 px, below body text (60 px).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FS=40
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Helvetica Neue","Helvetica","Arial"],"font.size":FS,
  "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":2.4,"xtick.major.width":2.4,"ytick.major.width":2.4,
  "xtick.major.size":9,"ytick.major.size":9,"svg.fonttype":"none","axes.titlesize":FS,"axes.titleweight":"bold"})
RED="#8F2034"; GRAY="#B5B5B5"; BLUE="#7FA8C9"; PINK="#D9A0A8"; LRED="#C0505F"; GRN="#2E7D4F"
from pathlib import Path
O=str(Path(__file__).resolve().parent / "assets")+"/"
def save(fig,n): fig.savefig(O+n+".svg"); fig.savefig(O+n+".png",dpi=100)
def bold_ours(ax):
    for t in ax.get_xticklabels()+ax.get_yticklabels():
        if "ours" in t.get_text(): t.set_fontweight("bold"); t.set_color(RED)
# (3) LLM responsiveness  2260 x 760 px: first token + decode, three cases
fig,axs=plt.subplots(1,2,figsize=(22.6,5.6),gridspec_kw={"wspace":0.08})
cases=["Run together","Per-step","Per-block (ours)"]; cols=[GRAY,BLUE,RED]
spec=[("First token (ms, ↓)",[228,273,129],"{:.0f}",84,340,"  (2.1×)"),("Decode (tok/s, ↑)",[26.0,80.7,83.5],"{:.0f}",106.2,140,"  (3.2×)")]
for k,(ax,(title,v,fmt,ref,xl,mult)) in enumerate(zip(axs,spec)):
    b=ax.barh(range(3),v,color=cols,edgecolor="black",lw=2.2,height=0.5)
    for i,(r,x) in enumerate(zip(b,v)):
        ax.text(x+xl*0.015,r.get_y()+r.get_height()/2,fmt.format(x)+(mult if i==2 else ""),va="center",bbox=dict(facecolor="white",edgecolor="none",pad=1),fontweight="bold" if i==2 else "normal",color=RED if i==2 else "black")
    ax.axvline(ref,ls=(0,(5,3)),color=GRN,lw=4,zorder=0)
    ax.text(ref+xl*0.01 if k==0 else ref-xl*0.01,-0.72,"LLM alone",color=GRN,va="bottom",ha="left" if k==0 else "right",fontsize=FS-4,fontweight="bold")
    ax.set_yticks(range(3)); ax.set_yticklabels(cases if k==0 else ["","",""]); ax.invert_yaxis(); ax.set_xlim(0,xl); ax.set_ylim(2.45,-1.25)
    ax.set_title(title,loc="left",pad=12)
    bold_ours(ax)
fig.subplots_adjust(left=0.205,right=0.985,top=0.84,bottom=0.15); save(fig,"llm")
print("ok")
