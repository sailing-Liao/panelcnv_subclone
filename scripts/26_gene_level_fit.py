#!/usr/bin/env python3
"""
基因级闭环：把"事件"换成"每个基因"，用全部 520 个基因一起估比例。

对每个基因 g:
    g_g = (2^r - 1) * 2 / (rho * sign(r))
    该值应落在 {0(正常/未变), w(克隆A), 1-w(克隆B), 1(树干)}
    -> 用全部基因（而不是 18 个事件）一起估 w，再回头给每个基因一个归属
这就是"用比例反套到其它基因 + 用其它基因的误差反过来调比例"的直接实现。
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
OUT="data/panel27/gene_level_fit.csv"; OUT_G="data/panel27/gene_level_assign.csv"
GCAP=1.5

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    rows=[]; assigns=[]
    for s,gr in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        gr=gr.sort_values(["chrnum","start"]).copy()
        dev=gr.r.values-gr.r.median()
        sd=np.sign(dev); sd[sd==0]=1
        g=(2**dev-1)*2.0/(Rp*sd)
        m=(np.abs(dev)>0.05)&(np.abs(g)<=GCAP)
        gg=g[m]; wt=1.0/(1.0+gg**2)
        best=(np.inf,None)
        for w in np.arange(0.05,0.96,0.005):
            cen=np.array([0.0,w,1-w,1.0])
            lab=np.argmin(np.abs(gg[:,None]-cen[None,:]),axis=1)
            e=float(np.average((gg-cen[lab])**2,weights=wt))
            if e<best[0]: best=(e,float(w))
        e,w=best
        cen=np.array([0.0,w,1-w,1.0])
        lab=np.argmin(np.abs(g[:,None]-cen[None,:]),axis=1)
        f=np.array([0.0,w,1-w,1.0])[lab]
        pred=np.log2(1+Rp*sd*f/2.0)
        resid=gr.r.values-pred
        R2=float(1-np.sum(resid**2)/np.sum(gr.r.values**2))
        frac=np.array([np.mean(lab==k) for k in range(4)])
        rows.append(dict(sample=s,rho=round(Rp,3),w=round(w,3),err=round(e,4),
                         R2_gene=round(R2,3),resid_sd=round(float(resid.std()),3),
                         pct_absent=round(100*frac[0],1),pct_A=round(100*frac[1],1),
                         pct_B=round(100*frac[2],1),pct_trunk=round(100*frac[3],1)))
        gr["assign"]=[["absent","cloneA","cloneB","trunk"][k] for k in lab]
        gr["g_value"]=np.round(g,3); gr["pred"]=np.round(pred,3); gr["resid"]=np.round(resid,3)
        assigns.append(gr[["sample","gene","chr","start","r","assign","g_value","pred","resid"]])
    T=pd.DataFrame(rows); A=pd.concat(assigns,ignore_index=True)
    T.to_csv(OUT,index=False); A.to_csv(OUT_G,index=False)
    print(T.to_string(index=False))
    print(f"\n基因级 R² 中位 {T.R2_gene.median():.3f}  残差 SD 中位 {T.resid_sd.median():.3f}")
    print(f"w 中位 {T.w.median():.3f}")
    print(f"\n各归属占比（中位）: 未变 {T.pct_absent.median():.0f}%  克隆A {T.pct_A.median():.0f}%  克隆B {T.pct_B.median():.0f}%  树干 {T.pct_trunk.median():.0f}%")

if __name__=="__main__": main()
