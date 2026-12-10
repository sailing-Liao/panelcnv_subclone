#!/usr/bin/env python3
"""图 2：全队列的留出得分差
左栏 test_K2 - test_K1，右栏 test_K3 - test_K2
画出 0 线、决策阈值（K=2 用 -10，K=3 用 +10），并标出最终选的 K
输出 figures/fig2_cohort.png/.svg + figures/fig2_cohort.csv
"""
import sys; sys.path.insert(0,"scripts")
from _font import setup
plt=setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

COL_POS="#c0392b"; COL_NEG="#1f5fa8"; COL_REF="#8a8a8a"

def main():
    T=pd.read_csv("data/panel27/joint_v2.csv")
    T["d21"]=(T.test_K2-T.test_K1).round(1)
    T["d32"]=(T.test_K3-T.test_K2).round(1)
    def pick(r):
        if r.d21<-10: return 1
        if r.d32>10:  return 3
        return 2
    T["K"]=T.apply(pick,axis=1)
    T=T.sort_values("d21").reset_index(drop=True)
    T.to_csv("figures/fig2_cohort.csv",index=False)
    n=len(T); y=np.arange(n)
    fig,axes=plt.subplots(1,2,figsize=(9.2,0.28*n+1.6),sharey=True,
                          gridspec_kw=dict(wspace=0.06,left=0.10,right=0.97,top=0.88,bottom=0.14))
    # 左：K2 vs K1
    ax=axes[0]
    ax.barh(y,T.d21,color=[COL_POS if v>0 else COL_NEG for v in T.d21],height=.68,zorder=3)
    ax.axvline(0,color=COL_REF,lw=1,zorder=2)
    ax.axvline(-10,color=COL_REF,lw=1.1,ls="--",zorder=2)
    ax.text(-10,n*0.5,"阈值 −10",fontsize=7,color="#555",ha="right",va="center",rotation=90)
    ax.set_xlabel("留出得分差：K=2 减 K=1",fontsize=9)
    ax.set_title("增加第 2 个克隆，留出观测解释变好了吗？",fontsize=9.5,loc="left")
    ax.set_yticks(y); ax.set_yticklabels(T["sample"],fontsize=7.5)
    ax.tick_params(labelsize=8,length=0); ax.grid(alpha=.25,axis="x",zorder=0)
    ax.set_xlim(min(-20,T.d21.min()-5),T.d21.max()*1.12)
    # 右：K3 vs K2
    ax=axes[1]
    ax.barh(y,T.d32,color=[COL_POS if v>0 else COL_NEG for v in T.d32],height=.68,zorder=3)
    ax.axvline(0,color=COL_REF,lw=1,zorder=2)
    ax.axvline(10,color=COL_REF,lw=1.1,ls="--",zorder=2)
    ax.text(10,n*0.5,"阈值 +10",fontsize=7,color="#555",ha="left",va="center",rotation=90)
    ax.set_xlabel("留出得分差：K=3 减 K=2",fontsize=9)
    ax.set_title("再增加第 3 个克隆，还有改善吗？",fontsize=9.5,loc="left")
    ax.tick_params(labelsize=8,length=0); ax.grid(alpha=.25,axis="x",zorder=0)
    ax.set_xlim(min(-5,T.d32.min()-2),max(20,T.d32.max()+3))
    # 右端标注最终 K
    for i,r in T.iterrows():
        c={"1":"#1f5fa8","2":"#444","3":"#c0392b"}[str(int(r.K))]
        ax.text(1.012,i,f"K={int(r.K)}",transform=ax.get_yaxis_transform(),
                fontsize=7.5,color=c,va="center",ha="left",fontweight="bold")
    fig.suptitle("全队列 26 例：留出得分差与最终的 K（事件内 SNP 留出，双向 × 2 次重复）",
                 fontsize=10.5,x=0.02,ha="left",y=0.97)
    fig.text(0.02,0.005,"红 = 更复杂模型更好   蓝 = 更简单模型更好   虚线 = 代码实际使用的决策阈值",
             fontsize=7.8,color="#333")
    fig.savefig("figures/fig2_cohort.png",dpi=200,bbox_inches="tight")
    fig.savefig("figures/fig2_cohort.svg",bbox_inches="tight")
    print("写出 figures/fig2_cohort.png / .svg / .csv")
    print(f"  K=2 vs K=1: 中位 {T.d21.median():+.1f}, 强证据 {int((T.d21>10).sum())}/{n}")
    print(f"  K=3 vs K=2: 中位 {T.d32.median():+.1f}, 强证据 {int((T.d32>10).sum())}/{n}")
    print(f"  最终 K 分布: {T.K.value_counts().sort_index().to_dict()}")

if __name__=="__main__": main()
