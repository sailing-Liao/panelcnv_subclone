#!/usr/bin/env python3
"""
按用户要求：用先验构造"正常 + 克隆A + 克隆B"的矩阵，再拆出比例。

矩阵形式（每个样本一张）
    y (520 个基因的 log2 比值)  =  (正常, 克隆A, 克隆B) 的线性组合
    H_normal[g] = 2          （所有基因 CN=2）
    H_A[g]      = 2 + 该克隆携带的事件的 δ
    H_B[g]      = 2 + ...
    权重：正常 = 1-ρ（来自 BAF-LOH），克隆A = ρw，克隆B = ρ(1-w)

ρ 已知 → 正常列被"钉死"，不再和倍性纠缠。
归属枚举 = 先验约束（事件只能整块归属）。
"""
import itertools, json, os
import numpy as np, pandas as pd

RHO = "data/panel27/rho_from_loh_baf.csv"
CCF = "data/panel27/subclone_ccf.csv"
PRIOR = "data/prior/gastric_cnv_prior.csv"
RMAT = "data/panel27/r_matrix_fixed.tsv"
OUT = "data/panel27/matrix_decomp.csv"

def main():
    rho = pd.read_csv(RHO).set_index("sample").rho.to_dict()
    C = pd.read_csv(CCF).drop_duplicates(["sample","event"])
    P = pd.read_csv(PRIOR)
    dt = {r["event_id"]: r["event_type"] for r in P.to_dict("records")}
    dl = lambda e: 1.0 if dt.get(e) in ("gain","amp") else -1.0
    cooc=set(); mutex=set()
    for r in P.to_dict("records"):
        a=r["event_id"]
        for b in str(r["cooccur_with"]).replace("nan","").split(","):
            if b.strip(): cooc.add(tuple(sorted([a,b.strip()])))
        for b in str(r["mutually_exclusive_with"]).replace("nan","").split(","):
            if b.strip(): mutex.add(tuple(sorted([a,b.strip()])))

    rows=[]
    for s,d in C.groupby("sample"):
        R=rho.get(s,np.nan)
        if not np.isfinite(R): continue
        names=d.event.tolist(); dev=d.dev.values; delta=np.array([dl(e) for e in names])
        n=len(names); mx=np.max(np.abs(dev))
        strong=[i for i in range(n) if abs(dev[i])>0.6*mx]
        weak=[i for i in range(n) if abs(dev[i])<0.08]
        mid=[i for i in range(n) if i not in strong and i not in weak]
        if len(mid)>7:
            keep=sorted(mid,key=lambda i:-abs(dev[i]))[:7]; weak+=[i for i in mid if i not in keep]; mid=keep
        wg=np.arange(0.05,0.96,0.02)
        best=(np.inf,None)
        for a in itertools.product([0,1,2],repeat=len(mid)):
            lab=np.full(n,-1); lab[strong]=2
            for i,x in zip(mid,a): lab[i]=x
            prior=0.0
            for x,y in cooc:
                if x in names and y in names:
                    ix,iy=names.index(x),names.index(y)
                    if lab[ix]>=0 and lab[iy]>=0 and lab[ix]==lab[iy]: prior+=1
            for x,y in mutex:
                if x in names and y in names:
                    ix,iy=names.index(x),names.index(y)
                    if lab[ix]>=0 and lab[iy]>=0 and lab[ix]==lab[iy]: prior-=3
            u=np.where(lab>=0)[0]
            if len(u)<3: continue
            for w in wg:
                f=np.where(lab==2,1.0,np.where(lab==0,w,np.where(lab==1,1-w,0.0)))
                x=delta[u]*f[u]; y=dev[u]
                k=float(np.dot(x,y)/max(np.dot(x,x),1e-12))
                if k<=0: continue
                e=float(np.mean((y-k*x)**2))-0.002*prior
                if e<best[0]: best=(e,(k,float(w),lab.copy(),prior))
        if best[1] is None: continue
        err,(k,w,lab,pr)=best
        wA=w; wB=1-w
        rows.append(dict(sample=s, rho=round(R,3),
                         normal_pct=round(100*(1-R),1),
                         cloneA_pct=round(100*R*wA,1),
                         cloneB_pct=round(100*R*wB,1),
                         w_A_of_tumor=round(wA,3),
                         err=round(err,4),
                         n_trunk=int((lab==2).sum()), n_A=int((lab==0).sum()),
                         n_B=int((lab==1).sum()), n_weak=int((lab==-1).sum()),
                         events_A=";".join([names[i] for i in range(n) if lab[i]==0]),
                         events_B=";".join([names[i] for i in range(n) if lab[i]==1]),
                         events_trunk=";".join([names[i] for i in range(n) if lab[i]==2])))
    T=pd.DataFrame(rows).sort_values("err")
    T.to_csv(OUT,index=False)
    print(T[["sample","rho","normal_pct","cloneA_pct","cloneB_pct","w_A_of_tumor","err"]].to_string(index=False))
    print(f"\n正常% 中位 {T.normal_pct.median():.0f}  克隆A% 中位 {T.cloneA_pct.median():.0f}")

if __name__=="__main__": main()
