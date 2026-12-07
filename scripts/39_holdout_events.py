#!/usr/bin/env python3
"""
事件留出验证：一半事件估 w 与尺度，预测另一半事件的 g 值。

这是 docs/20、README 里 R²=0.713 的生成脚本（此前缺失）。
输出: data/panel27/holdout_events.csv
"""
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; STATES="data/panel27/baf_states.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/panel27/holdout_events.csv"
REPS=100; WG=np.arange(0.05,0.96,0.01)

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
    rng=np.random.default_rng(0); res=[]
    for s,d in D.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        d=d.copy()
        d["delta"]=[dl(a,b,e) for a,b,e in zip(d.state,d.cn,d.event)]
        d=d[d.delta!=0]
        if len(d)<8: continue
        g=(2**d.dev.values-1)/d.delta.values
        for _ in range(REPS):
            idx=rng.permutation(len(g)); h=len(g)//2
            tr,te=idx[:h],idx[h:]
            k=float(np.max(np.abs(g[tr])))
            if k<=0: continue
            gt=g[tr]/k; best=(np.inf,None)
            for w in WG:
                cen=np.array([0.0,w,1-w,1.0])
                lb=np.argmin(np.abs(gt[:,None]-cen[None,:]),axis=1)
                e=float(np.mean((gt-cen[lb])**2))
                if e<best[0]: best=(e,w)
            w=best[1]; cen=np.array([0.0,w,1-w,1.0])*k
            lb=np.argmin(np.abs(g[te][:,None]-cen[None,:]),axis=1)
            sst=np.sum((g[te]-g[te].mean())**2)
            r2=1-np.sum((g[te]-cen[lb])**2)/sst if sst>1e-9 else np.nan
            res.append(dict(sample=s,w=w,r2=r2))
    T=pd.DataFrame(res)
    per=T.groupby("sample").agg(w=("w","median"),r2=("r2","median"),n=("r2","size")).reset_index()
    per.to_csv(OUT,index=False)
    print(per.round(3).to_string(index=False))
    print(f"\n留出 R² 中位 {per.r2.median():.3f}; >0.5: {int((per.r2>0.5).sum())}/{len(per)}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
