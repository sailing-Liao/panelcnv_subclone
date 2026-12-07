#!/usr/bin/env python3
"""
用交叉验证选 K=1 / K=2（替代"误差降 15%"这个拍脑袋阈值）

为什么需要换
------------
两个模型的离散自由度都很大（K=1 有 2^m 种子集，K=2 有 4^m 种归属），
"训练误差降 15%" 必然被更灵活的 K=2 满足 —— 实测 25/27 都被判成双克隆，
是过拟合，不是真有第二个克隆。

做法
----
把事件随机对半分：
  训练半：拟合 (κ) 或 (κ, w) + 归属
  测试半：用拟合出的 κ、w 预测（邻近中心），算 SSE
重复 REPS 次，取测试 SSE 中位。K=2 只有在测试 SSE 明显更低时才采纳。

输出: data/panel27/k_selection_cv.csv
"""
import itertools
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; STATES="data/panel27/baf_states.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/panel27/k_selection_cv.csv"
MAXE=5; REPS=15; WG=np.arange(0.10,0.91,0.10)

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
    rng=np.random.default_rng(0); rows=[]
    for s,d in D.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): 
            rows.append(dict(sample=s,cv_k1=np.nan,cv_k2=np.nan,verdict="无纯度")); continue
        d=d.copy(); d["delta"]=[dl(a,b,e) for a,b,e in zip(d.state,d.cn,d.event)]
        d=d[d.delta!=0]
        if len(d)<6:
            rows.append(dict(sample=s,cv_k1=np.nan,cv_k2=np.nan,verdict="事件不足")); continue
        g=(2**d.dev.values-1)/d.delta.values
        n=len(g); err1=[]; err2=[]
        for _ in range(REPS):
            idx=rng.permutation(n); h=min(max(3,n//2),MAXE)
            tr,te=idx[:h],idx[h:]
            if len(te)<2: continue
            # K=1: 训练半选子集与 kappa
            gt=g[tr]; best=(np.inf,None)
            for mask in itertools.product([0,1],repeat=len(tr)):
                f=np.array(mask,float)
                if f.sum()<2: continue
                u=f>0; k=float(np.dot(f[u],gt[u])/np.dot(f[u],f[u]))
                if k<=0: continue
                e=float(np.mean((gt-k*f)**2))
                if e<best[0]: best=(e,k)
            if best[1] is None: continue
            k1=best[1]; gt_te=g[te]
            fte=(np.abs(gt_te-k1)<np.abs(gt_te)).astype(float)
            err1.append(float(np.mean((gt_te-k1*fte)**2)))
            # K=2: 训练半选归属与 (kappa,w)
            best=(np.inf,None)
            for assign in itertools.product([0,1,2,3],repeat=len(tr)):
                for w in WG:
                    f=np.array([w if a==0 else (1-w if a==1 else (1.0 if a==2 else 0.0)) for a in assign])
                    u=f>0
                    if u.sum()<2: continue
                    k=float(np.dot(f[u],gt[u])/np.dot(f[u],f[u]))
                    if k<=0: continue
                    e=float(np.mean((gt-k*f)**2))
                    if e<best[0]: best=(e,(k,w))
            if best[1] is None: continue
            k2,w2=best[1]
            cen=np.array([0.0,w2,1-w2,1.0])*k2
            fte=cen[np.argmin(np.abs(gt_te[:,None]-cen[None,:]),axis=1)]
            err2.append(float(np.mean((gt_te-fte)**2)))
        if not err1 or not err2:
            rows.append(dict(sample=s,cv_k1=np.nan,cv_k2=np.nan,verdict="无法判定")); continue
        m1=float(np.median(err1)); m2=float(np.median(err2))
        v = "双克隆" if m2 < 0.85*m1 else "单克隆"
        rows.append(dict(sample=s,cv_k1=round(m1,4),cv_k2=round(m2,4),
                         ratio=round(m2/m1,3) if m1>0 else np.nan, verdict=v))
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print(T.to_string(index=False))
    print(f"\n双克隆 {int((T.verdict=='双克隆').sum())}  单克隆 {int((T.verdict=='单克隆').sum())}  "
          f"其他 {int((~T.verdict.isin(['双克隆','单克隆'])).sum())}")

if __name__=="__main__": main()
