#!/usr/bin/env python3
"""自洽性检查：用自适应 K 的结果重算预测值，和实际观测比。"""
import itertools, os
import numpy as np, pandas as pd

RHO="data/panel27/rho_from_loh_baf.csv"; CCF="data/panel27/subclone_ccf.csv"
AK="data/panel27/adaptive_k_v2.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
RMAT="data/panel27/r_matrix_fixed.tsv"

def main():
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    C=pd.read_csv(CCF).drop_duplicates(["sample","event"])
    A=pd.read_csv(AK).set_index("sample")
    P=pd.read_csv(PRIOR)
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    dl=lambda e: 1.0 if dt.get(e) in ("gain","amp") else -1.0
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    ok=R[R.flag=="ok"]

    rows=[]; gene_rows=[]
    for s,d in C.groupby("sample"):
        if s not in A.index: continue
        a=A.loc[s]
        mod=a["model"]; Rp=float(a["rho"])
        names=d.event.tolist(); dev=d.dev.values
        delta=np.array([dl(e) for e in names])
        # 重建归属
        lab=np.full(len(names),-1)
        for i,e in enumerate(names):
            if e in str(a.get("events_trunk","")).split(";"): lab[i]=2
            elif e in str(a.get("events_A","")).split(";"): lab[i]=0
            elif e in str(a.get("events_B","")).split(";"): lab[i]=1
        is_dual = (mod == "双克隆")
        w = (float(a["cloneA_pct"])/100/Rp) if is_dual else 1.0
        # K=1 时 A 就是全部肿瘤
        f=np.where(lab==2,1.0,np.where(lab==0,w,np.where(lab==1,1-w,0.0)))
        u=np.where(lab>=0)[0]
        if len(u)<2: continue
        x=delta[u]*f[u]; y=dev[u]
        k=float(np.dot(x,y)/max(np.dot(x,x),1e-12))
        pred=k*x
        resid=y-pred
        ss=1-np.sum(resid**2)/max(np.sum((y-y.mean())**2),1e-12)
        rows.append(dict(sample=s,model=mod,n_events=len(u),
                         kappa_k=round(k,3),
                         rmse=round(float(np.sqrt(np.mean(resid**2))),4),
                         max_abs=round(float(np.max(np.abs(resid))),4),
                         R2=round(float(ss),3),
                         obs_range=round(float(np.ptp(y)),3)))
        # 基因级重建
        g=ok[ok["sample"]==s]; gd=dict(zip(g.gene,g.r))
        # 事件->基因 映射：用 prior 的基因清单
        ev_genes={}
        for r in P.to_dict("records"):
            ev_genes[r["event_id"]]=str(r["panel_genes_on_event"]).split(";")
        ev_genes["PHYS_9p21"]=["CDKN2A","CDKN2B","MTAP"]
        pred_g=pd.Series(0.0,index=g.gene.values)
        for i,e in enumerate(names):
            if lab[i]<0: continue
            fv=f[i]
            pr=np.log2(1+Rp*dl(e)*fv/2.0)
            for gg in ev_genes.get(e,[]):
                if gg in gd: pred_g[gg]=pr
        obs=g.r.values; prd=pred_g.values
        gene_rows.append(dict(sample=s,model=("双克隆" if is_dual else "单克隆"),n_genes=len(obs),
            corr=round(float(np.corrcoef(obs,prd)[0,1]),3) if np.std(prd)>1e-9 else np.nan,
            rmse_gene=round(float(np.sqrt(np.mean((obs-prd)**2))),4),
            rmse_null=round(float(np.sqrt(np.mean(obs**2))),4)))
    E=pd.DataFrame(rows); G=pd.DataFrame(gene_rows)
    print("=== 事件级自洽性")
    print(E.sort_values("R2",ascending=False).to_string(index=False))
    print(f"\n事件级 R² 中位 {E.R2.median():.3f}   RMSE 中位 {E.rmse.median():.4f}")
    print(f"  R²>0.8 的: {int((E.R2>0.8).sum())}/{len(E)}   R²>0.5 的: {int((E.R2>0.5).sum())}/{len(E)}")
    print("\n=== 基因级自洽性（把事件预测展开到 520 个基因）")
    print(G.sort_values("corr",ascending=False).to_string(index=False))
    print(f"\n基因级相关中位 {G['corr'].median():.3f}")
    print(f"基因级 RMSE 中位 {G.rmse_gene.median():.4f}（空模型 {G.rmse_null.median():.4f}）")
    E.to_csv("data/panel27/consistency_event.csv",index=False)
    G.to_csv("data/panel27/consistency_gene.csv",index=False)

if __name__=="__main__": main()
