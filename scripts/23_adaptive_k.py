#!/usr/bin/env python3
"""
自适应 K：能拆双克隆就拆，拆不动就退回单克隆。

判据：先按 K=2 自由拟合；若最优 w 贴在边界（<0.12 或 >0.88），
说明"第二个克隆"没有数据支撑 → 退回 K=1（正常 + 单个肿瘤克隆）。

输出：data/panel27/adaptive_k.csv
"""
import itertools, os
import numpy as np, pandas as pd

RHO="data/panel27/rho_from_loh_baf.csv"; CCF="data/panel27/subclone_ccf.csv"
PRIOR="data/prior/gastric_cnv_prior.csv"; OUT="data/panel27/adaptive_k.csv"
EDGE=0.12

def main():
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    C=pd.read_csv(CCF).drop_duplicates(["sample","event"])
    P=pd.read_csv(PRIOR)
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    dl=lambda e: 1.0 if dt.get(e) in ("gain","amp") else -1.0
    cooc=set(); mutex=set()
    for r in P.to_dict("records"):
        a=r["event_id"]
        for b in str(r["cooccur_with"]).replace("nan","").split(","):
            if b.strip(): cooc.add(tuple(sorted([a,b.strip()])))
        for b in str(r["mutually_exclusive_with"]).replace("nan","").split(","):
            if b.strip(): mutex.add(tuple(sorted([a,b.strip()])))
    def prior_score(lab,names):
        sc=0.0
        for x,y in cooc:
            if x in names and y in names:
                ix,iy=names.index(x),names.index(y)
                if lab[ix]>=0 and lab[iy]>=0 and lab[ix]==lab[iy]: sc+=1
        for x,y in mutex:
            if x in names and y in names:
                ix,iy=names.index(x),names.index(y)
                if lab[ix]>=0 and lab[iy]>=0 and lab[ix]==lab[iy]: sc-=3
        return sc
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
        # ---- K=2
        best2=(np.inf,None)
        for a in itertools.product([0,1,2],repeat=len(mid)):
            lab=np.full(n,-1); lab[strong]=2
            for i,x in zip(mid,a): lab[i]=x
            ps=prior_score(lab,names)
            u=np.where(lab>=0)[0]
            if len(u)<3: continue
            for w in np.arange(0.05,0.96,0.02):
                f=np.where(lab==2,1.0,np.where(lab==0,w,np.where(lab==1,1-w,0.0)))
                x=delta[u]*f[u]; y=dev[u]
                k=float(np.dot(x,y)/max(np.dot(x,x),1e-12))
                if k<=0: continue
                e=float(np.mean((y-k*x)**2))-0.002*ps
                if e<best2[0]: best2=(e,(k,float(w),lab.copy()))
        if best2[1] is None: continue
        e2,(k2,w2,lab2)=best2
        # ---- K=1（所有"存在"的事件都在唯一肿瘤克隆里，f=1）
        present=[i for i in range(n) if lab2[i]>=0]
        best1=(np.inf,None)
        if present:
            for mask in itertools.product([0,1],repeat=min(len(present),10)):
                if len(present)>10: break
                x=np.zeros(n)
                for i,m in zip(present,mask): x[i]=m
                if x.sum()<2: continue
                u=np.where(x>0)[0]
                xx=delta[u]; yy=dev[u]
                k=float(np.dot(xx,yy)/max(np.dot(xx,xx),1e-12))
                if k<=0: continue
                e=float(np.mean((yy-k*xx)**2))
                if e<best1[0]: best1=(e,(k,x.copy()))
        if best1[1] is None: best1=(e2,(k2,np.ones(n)))
        e1,(k1,pres)=best1
        use_k2 = (EDGE <= w2 <= 1-EDGE)
        if use_k2:
            rows.append(dict(sample=s, model="双克隆", rho=round(R,3),
                normal_pct=round(100*(1-R),1), cloneA_pct=round(100*R*w2,1),
                cloneB_pct=round(100*R*(1-w2),1), tumor_pct=round(100*R,1),
                err=round(e2,4),
                cloneA_events=";".join([names[i] for i in range(n) if lab2[i]==0]),
                cloneB_events=";".join([names[i] for i in range(n) if lab2[i]==1]),
                shared_events=";".join([names[i] for i in range(n) if lab2[i]==2])))
        else:
            rows.append(dict(sample=s, model="单克隆", rho=round(R,3),
                normal_pct=round(100*(1-R),1), cloneA_pct=round(100*R,1),
                cloneB_pct=0.0, tumor_pct=round(100*R,1),
                err=round(e1,4),
                cloneA_events=";".join([names[i] for i in range(n) if pres[i]>0]),
                cloneB_events="", shared_events=""))
    T=pd.DataFrame(rows)
    T.to_csv(OUT,index=False)
    print(T[["sample","model","rho","normal_pct","cloneA_pct","cloneB_pct","err"]].to_string(index=False))
    print(f"\n双克隆 {int((T.model=='双克隆').sum())} 例, 单克隆 {int((T.model=='单克隆').sum())} 例")
    print(f"正常% 中位 {T.normal_pct.median():.0f}")

if __name__=="__main__": main()
