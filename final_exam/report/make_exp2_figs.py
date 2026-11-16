import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
D=str(HERE/"beknur/outputs/VisuoGrasp_outputs")+"/"; O=str(HERE/"figures/exp2")+"/"
BLUE,ORANGE,AQUA="#2a78d6","#eb6834","#1baf7a"
INK,MUTE,GRID="#0b0b0b","#52514e","#e3e2de"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":MUTE,"axes.labelcolor":INK,
    "xtick.color":MUTE,"ytick.color":MUTE,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
    "grid.color":GRID,"grid.linewidth":0.6,"axes.axisbelow":True,"legend.frameon":False,"savefig.bbox":"tight"})
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0,c-h),min(1,c+h)

# --- 1. learning curves
e=pd.read_csv(D+"place_run_seed0/episodes.csv"); W=100
fig,(a0,a1)=plt.subplots(2,1,figsize=(6.4,4.2),sharex=True,gridspec_kw={"height_ratios":[1,2.6],"hspace":0.12})
a0.plot(e.elapsed_h,e.difficulty,color=MUTE,lw=1.6); a0.set_ylabel("task difficulty",labelpad=8); a0.set_ylim(0,1.05)
a0.text(e.elapsed_h.max(),0.55,"curriculum: 0 = short tasks,\n1 = including corner to corner",ha="right",va="top",fontsize=7.5,color=MUTE)
for col,c,l in (("placed",BLUE,"placed"),("carried",AQUA,"carried"),("fell",ORANGE,"fell")):
    r=e[col].rolling(W,min_periods=W//2).mean(); a1.plot(e.elapsed_h,r*100,color=c,lw=1.8,label=l)
    a1.set_xlabel("training time (h)"); a1.set_ylabel("share of episodes (%)\n(moving average, 100 episodes)"); a1.set_ylim(0,70); a1.set_xlim(0,e.elapsed_h.max()+0.1)
a1.legend(loc="upper right",ncol=3)
fig.savefig(O+"curves.pdf"); plt.close(fig)

# --- 2. validation eval
v=pd.read_csv(D+"place_run_seed0/eval.csv")
fig,ax=plt.subplots(figsize=(6.4,2.8))
ax.plot(v.elapsed_h,v.placed*100,"o-",color=BLUE,lw=1.6,ms=4,label="placed"); ax.plot(v.elapsed_h,v.carried*100,"s-",color=AQUA,lw=1.6,ms=4,label="carried")
i=v.placed.idxmax(); ax.annotate("selected model\n(best placed = 22%)",(v.elapsed_h[i],v.placed[i]*100),xytext=(v.elapsed_h[i]+0.3,34),fontsize=8,color=INK,arrowprops=dict(arrowstyle="-",color=MUTE))
ax.set_xlabel("training time (h)"); ax.set_ylabel("validation (18 episodes), %"); ax.set_ylim(0,50); ax.legend(loc="upper left",ncol=2)
fig.savefig(O+"eval.pdf"); plt.close(fig)

# --- 3. comparison of policies (n=18)
n=18
data={"trained (SAC)":(BLUE,dict(grasped=.50,carried=.2778,placed=.2222,fell=.1667),0.095),
      "scripted":(ORANGE,dict(grasped=.7222,carried=.6667,placed=.3333,fell=.3889),0.426),
      "Part 2 level A":(AQUA,dict(grasped=.7778,carried=.3333,placed=.2222,fell=.2778),0.254)}
mets=["grasped","carried","placed","fell"]; lab=["grasped","carried","placed\n(within 3 cm)","fell /\nflew off"]
fig,(ax,ax2)=plt.subplots(1,2,figsize=(6.8,3.0),gridspec_kw={"width_ratios":[3.6,1.2],"wspace":0.28})
w=0.25
for j,(nm,(c,m,sp)) in enumerate(data.items()):
    x=np.arange(4)+(j-1)*w; y=[m[k]*100 for k in mets]
    err=np.array([[m[k]*100-wilson(round(m[k]*n),n)[0]*100, wilson(round(m[k]*n),n)[1]*100-m[k]*100] for k in mets]).T
    ax.bar(x,y,w*0.9,color=c,label=nm,yerr=err,error_kw=dict(ecolor=MUTE,lw=0.8,capsize=1.5))
ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylabel("% of episodes (n = 18)"); ax.set_ylim(0,100); ax.legend(loc="upper right",fontsize=7.5,ncol=1)
ax.grid(axis="x",visible=False)
for j,(nm,(c,m,sp)) in enumerate(data.items()):
    ax2.bar(j,sp,0.7,color=c); ax2.text(j,sp+0.012,f"{sp:.2f}",ha="center",fontsize=8,color=INK)
ax2.set_xticks([]); ax2.set_ylabel("peak object speed\nafter release (m/s)"); ax2.set_ylim(0,0.5); ax2.grid(axis="x",visible=False)
fig.savefig(O+"compare.pdf"); plt.close(fig)

# --- 4. per-object, trained final test (n=10 each, 60 episodes)
obj=["sphere","box","cylinder","ellipsoid","capsule","torus"]; ru=["sphere","box","cylinder","ellipsoid","capsule","ring"]
gr=[70,40,90,10,10,0]; ca=[50,20,60,0,10,0]; pl=[0,20,40,0,0,0]
fig,ax=plt.subplots(figsize=(6.4,2.8)); x=np.arange(6); w=0.26
ax.bar(x-w,gr,w*0.9,color=ORANGE,label="grasped"); ax.bar(x,ca,w*0.9,color=AQUA,label="carried"); ax.bar(x+w,pl,w*0.9,color=BLUE,label="placed")
ax.set_xticks(x); ax.set_xticklabels(ru); ax.set_ylabel("% (n = 10 per shape)"); ax.set_ylim(0,100); ax.legend(ncol=3,loc="upper right",fontsize=7.5); ax.grid(axis="x",visible=False)
fig.savefig(O+"objects.pdf"); plt.close(fig)

# --- 5. phases timeline
ph=[("grasp",80,"#c8d9f0"),("lift",25,"#a9c4e8"),("move",62,"#8bb0e0"),("lower",30,"#6c9bd8"),("release",48,"#f2b79c"),("retreat",25,"#e9967a"),("settle",70,"#d9d8d3")]
fig,ax=plt.subplots(figsize=(6.6,1.5)); s=0
for nm,l,c in ph:
    ax.barh(0,l,left=s,color=c,edgecolor="white",height=0.6,linewidth=1.5)
    ax.text(s+l/2,0,nm if l>30 else "",ha="center",va="center",fontsize=8,color=INK)
    if l<=30: ax.text(s+l/2,0.42,nm,ha="center",va="bottom",fontsize=7,color=INK,rotation=0)
    s+=l
ax.set_xlim(0,340); ax.set_ylim(-0.5,0.95); ax.set_yticks([]); ax.set_xlabel("episode steps (20 Hz; 340 in total; move depends on the distance, about d / 0.012 m; settle = remainder)")
ax.grid(False); ax.spines["left"].set_visible(False)
fig.savefig(O+"phases.pdf"); plt.close(fig)

print("ok")
