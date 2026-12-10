#!/usr/bin/env python3
"""图 3：PT19 的逐基因 CN 后验（克隆 A / B 并排热图）
横轴 = 整数 CN，纵轴 = 基因，颜色 = P(C_k = CN)
输出 figures/fig3_posterior.png/.svg + figures/fig3_posterior.csv
"""
import sys; sys.path.insert(0,"scripts")
from _font import setup
plt=setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SAMPLE="PT19"
GENES=[
    ("MTAP","DEL_MTAP","缺失，后验集中"),
    ("CDKN2A","DEL_CDKN2A","缺失，后验集中"),
    ("MET","AMP_MET","正常，后验集中"),
    ("EGFR","AMP_EGFR","正常，后验集中"),
    ("CCND1","AMP_CCND1","正常，后验集中"),
    ("ERBB2","AMP_ERBB2","扩增，后验中等"),
    ("MYC","AMP_MYC","扩增，后验中等"),
    ("TOP2A","ARM_17q","后验分散"),
    ("CCNE1","AMP_CCNE1","后验分散"),
    ("MAPK3","(先验未覆盖)","后验分散"),
]
CMAX=10
# 蓝色系（观测色）→ 白 → 红色系（模型色）
CMAP=LinearSegmentedColormap.from_list("obs_mod",["#ffffff","#c9d8ea","#7fa6cd","#c0392b"])

def main():
    P=pd.read_csv("data/panel27/gene_cn_prob_v5.csv")
    x=P[P["sample"]==SAMPLE]
    pcols=[f"P_CN{c}" for c in range(CMAX+1)]
    genes=[g for g,_,_ in GENES]
    rows=[]
    for g,ev,note in GENES:
        sub=x[x.gene==g].sort_values("clone")
        if len(sub)==0: print(f"  警告: {g} 无记录"); continue
        for r in sub.itertuples():
            rows.append(dict(sample=SAMPLE,gene=g,clone=int(r.clone),w=r.w,
                             cbar=r.cbar,event=r.event_id,note=note,
                             maxP=max(getattr(r,c) for c in pcols),
                             **{c:getattr(r,c) for c in pcols}))
    df=pd.DataFrame(rows); df.to_csv("figures/fig3_posterior.csv",index=False)
    clones=sorted(df.clone.unique())
    fig,axes=plt.subplots(1,len(clones),figsize=(9.8,5.8),
                          gridspec_kw=dict(wspace=0.06,left=0.07,right=0.76,top=0.88,bottom=0.20))
    axes=np.atleast_1d(axes)
    for ci,cl in enumerate(clones):
        ax=axes[ci]
        M=np.array([df[(df.gene==g)&(df.clone==cl)][pcols].values[0] for g in genes])
        im=ax.imshow(M,aspect="auto",cmap=CMAP,vmin=0,vmax=1,interpolation="nearest")
        ax.set_xticks(range(CMAX+1)); ax.set_xticklabels(range(CMAX+1),fontsize=8)
        ax.set_yticks(range(len(genes)))
        w=df[(df.clone==cl)].w.iloc[0]
        ax.set_title(f"克隆 {'AB'[ci]}   w = {w:.2f}",fontsize=10,pad=5)
        ax.set_yticklabels([f"{g}" for g in genes] if ci==0 else [],fontsize=8.5)
        ax.set_xlabel("拷贝数 CN",fontsize=9)
        ax.tick_params(length=0)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v=M[i,j]
                if v>=0.02:
                    txt="1" if v>0.995 else f"{v:.2f}"[1:]
                    ax.text(j,i,txt,ha="center",va="center",fontsize=6.2,
                            color=("white" if v>0.65 else "#333"))
    # 右侧注释列（用独立 axis，不与色条冲突）
    axn=fig.add_axes([0.775,axes[0].get_position().y0,0.22,axes[0].get_position().height])
    axn.axis("off")
    for i,(g,ev,note) in enumerate(GENES):
        axn.text(0,1-(i+0.5)/len(GENES),note,fontsize=7.4,va="center",ha="left",color="#444",
                 transform=axn.transAxes)
    cax=fig.add_axes([0.24,0.095,0.36,0.020])
    cb=fig.colorbar(im,cax=cax,orientation="horizontal")
    cb.set_label("P(克隆 CN = k)",fontsize=8.5,labelpad=2); cb.ax.tick_params(labelsize=7.5)
    cb.ax.xaxis.set_label_position("top"); cb.ax.xaxis.set_ticks_position("bottom")
    fig.suptitle(f"{SAMPLE}：每个克隆在每个基因上的 CN 后验（K={len(clones)}，ρ=0.45）",
                 fontsize=11,x=0.02,ha="left",y=0.98)
    fig.text(0.07,0.012,"颜色越深 = 该 CN 的概率越高。上 5 行后验集中（能下结论）；下 3 行后验分散（多种解释并存）。",
             fontsize=7.8,color="#333")
    fig.savefig("figures/fig3_posterior.png",dpi=200,bbox_inches=None)
    fig.savefig("figures/fig3_posterior.svg",bbox_inches=None)
    print("写出 figures/fig3_posterior.png / .svg / .csv")
    # 控制台摘要
    for g in genes:
        sub=df[df.gene==g]
        print(f"  {g:<8s} cbar={sub.cbar.iloc[0]:>5.2f}  " +
              "  ".join(f"{'AB'[int(r.clone)-1]}:{r.maxP:.2f}" for r in sub.itertuples()))

if __name__=="__main__": main()
