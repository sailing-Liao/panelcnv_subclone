#!/usr/bin/env python3
"""
K 扫描：K=1,2,3,4,5... 直到先验难以分解

利用一个关键恒等式（见 docs/00）
    κ = Σ_k κ·w_k        （各克隆水平之和 = 树干水平）
所以对任意 K，若把事件按 g 从小到大分成 K+2 个**连续**区间
    [不存在(=0)] [克隆1] ... [克隆K] [树干(=κ)]
则 κ 由树干组给出，w_k = m_k/κ，并要求 Σ w_k ≈ 1。

因为 g 已排序，"分组"等价于在排序数组上选 K+1 个切点 —— 可以**精确枚举**。

输出每个样本 × 每个 K 的：切点、w_k、Σw 偏差、残差、拟合 R²。
"""
import itertools, sys
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; STATES="data/panel27/baf_states.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/panel27/k_sweep.csv"; OUT_D="data/panel27/k_sweep_detail.csv"

def compositions(n, k):
    """把 n 个有序元素切成 k 个非空连续块的所有切法"""
    for cuts in itertools.combinations(range(1, n), k-1):
        prev = 0
        out = []
        for c in cuts:
            out.append((prev, c)); prev = c
        out.append((prev, n))
        yield out

def main():
    C=pd.read_csv(CCF).drop_duplicates(["sample","event"])
    S=pd.read_csv(STATES)[["sample","event","state","cn"]]
    D=C.merge(S,on=["sample","event"],how="left")
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    dt={r["event_id"]:r["event_type"] for r in pd.read_csv(PRIOR).to_dict("records")}
    def dl(st,cn,e):
        if st=="CNLOH": return 0.0
        if np.isfinite(cn) and cn!=2: return float(cn)-2.0
        return 1.0 if dt.get(e) in ("gain","amp") else -1.0
    rows=[]; det=[]
    for s,d in D.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        d=d.copy(); d["delta"]=[dl(a,b,e) for a,b,e in zip(d.state,d.cn,d.event)]
        d=d[d.delta!=0]
        if len(d)<4: continue
        g=(2**d.dev.values-1)/d.delta.values
        o=np.argsort(g); g=g[o]; ev=d.event.values[o]
        n=len(g)
        for K in range(1,6):
            ngrp=K+2
            if n < ngrp: continue
            best=(np.inf,None)
            for comp in compositions(n, ngrp):
                means=[]
                pred=np.zeros(n); ok=True
                for gi_,(a,b) in enumerate(comp):
                    means.append(float(g[a:b].mean()))
                kappa=means[-1]
                if kappa<=0: continue
                # 硬约束 Σw=1：把各克隆组的水平归一化
                raw=np.array(means[1:-1],float)
                wsum_raw=raw.sum()/kappa
                if wsum_raw<=0: continue
                w_norm=raw/(raw.sum())          # 和为 1
                for gi_,(a,b) in enumerate(comp):
                    if gi_==0: pred[a:b]=0.0
                    elif gi_==ngrp-1: pred[a:b]=kappa
                    else: pred[a:b]=kappa*w_norm[gi_-1]
                wsum=wsum_raw
                resid=float(np.mean((g-pred)**2))
                score=resid          # Σw 只作为诊断（已硬约束）
                if score<best[0]:
                    best=(score,(comp,means,kappa,wsum,resid))
            if best[1] is None: continue
            comp,means,kappa,wsum,resid=best[1]
            sst=float(np.mean((g-g.mean())**2))
            R2=1-resid/sst if sst>1e-12 else np.nan
            w=[round(m/kappa,3) for m in means[1:-1]]
            rows.append(dict(sample=s,K=K,rho=round(Rp,3),n=n,
                             kappa=round(kappa,3),sum_w=round(wsum,3),
                             rmse=round(np.sqrt(resid),4),R2=round(R2,3)))
            det.append(dict(sample=s,K=K,groups="|".join(
                "/".join(ev[a:b]) for a,b in comp),
                means=[round(x,3) for x in means], w=w))
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    pd.DataFrame(det).to_csv(OUT_D,index=False)
    piv=T.pivot_table(index="sample",columns="K",values="R2")
    print("=== 各样本在不同 K 下的拟合 R²")
    print(piv.round(3).to_string())
    print("\n=== 各 K 的中位 R² 与 Σw 偏差")
    for K in sorted(T.K.unique()):
        x=T[T.K==K]
        print(f"  K={K}: R² 中位 {x.R2.median():.3f}   Σw 中位 {x.sum_w.median():.3f}  "
              f"|Σw-1| 中位 {x.sum_w.sub(1).abs().median():.3f}  样本数 {len(x)}")
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
