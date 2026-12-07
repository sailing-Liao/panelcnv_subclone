#!/usr/bin/env python3
"""
按你的方案：对每个基因解整数对 (ca, cb)

    观测:  c̄ = w·ca + (1−w)·cb        ca, cb ∈ {0..C} 整数
    其中   c̄ = [2^r·D − 2(1−ρ)] / ρ,   D = 2(1−ρ) + ρ·c_med

给定 (ρ, w, c_med)，每个基因只需在 (C+1)² 个整数对里找最接近的那个。
如果大量基因残差很大 → 说明 w（或 ρ、c_med）不对 → 回头调 w。

在 (w, c_med) 上做网格搜索，最小化全基因残差；再和事件级 w 对照。
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT="data/panel27/int_pair_fit.csv"; OUT_G="data/panel27/int_pair_genes.csv"
C=6

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    rho_map=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    pairs=np.array([(a,b) for a in range(C+1) for b in range(C+1)],float)
    print(f"整数对网格: {len(pairs)} 个 (ca,cb) x 0..{C}")

    rows=[]; gene_rows=[]
    for s,d in R.groupby("sample"):
        rho=rho_map.get(s,np.nan)
        if not np.isfinite(rho): continue
        dev=d.r.values-np.median(d.r.values)
        w0=float(ak.loc[s,"w"]) if s in ak.index else 0.5
        w0=min(max(w0,0.15),0.85)
        best=(np.inf,None)
        for cmed in (2.0,2.5,3.0,3.5):
            D=2*(1-rho)+rho*cmed
            cbar=(2**dev*D-2*(1-rho))/rho
            m=(cbar>-1.5)&(cbar<C+1.5)
            if m.sum()<100: continue
            for w in np.arange(0.15,0.86,0.01):
                cen=w*pairs[:,0]+(1-w)*pairs[:,1]
                cen=np.sort(cen)
                dif=np.abs(cbar[m][:,None]-cen[None,:])
                err=float(np.mean(np.min(dif,axis=1)**2))
                if err<best[0]: best=(err,(float(w),cmed,float(np.mean(np.min(dif,axis=1)<0.15))))
        if best[1] is None: continue
        err,(w,cmed,frac_ok)=best
        D=2*(1-rho)+rho*cmed
        cbar=(2**dev*D-2*(1-rho))/rho
        cen_all=(w*pairs[:,0]+(1-w)*pairs[:,1])
        dif=np.abs(cbar[:,None]-cen_all[None,:])
        j=np.argmin(dif,axis=1)
        ca=pairs[j,0]; cb=pairs[j,1]; resid=cbar-cen_all[j]
        # 次优间隔（判断唯一性）
        dsort=np.sort(dif,axis=1)
        gap=dsort[:,1]-dsort[:,0]
        rows.append(dict(sample=s,rho=round(rho,3),w_event=round(w0,3),
                         w_fit=round(w,3),c_med=cmed,
                         rmse=round(float(np.sqrt(err)),4),
                         frac_fit_ok=round(frac_ok,3),
                         frac_ambig=round(float(np.mean(gap<0.02)),3),
                         pct_diff=round(float(np.mean(ca!=cb)),3)))
        g=d[["sample","gene","chr","start","r"]].copy()
        g["cbar"]=np.round(cbar,3); g["ca"]=ca.astype(int); g["cb"]=cb.astype(int)
        g["resid"]=np.round(resid,3); g["max_cn"]=np.maximum(ca,cb)
        gene_rows.append(g)
    T=pd.DataFrame(rows); G=pd.concat(gene_rows,ignore_index=True)
    T.to_csv(OUT,index=False); G.to_csv(OUT_G,index=False)
    print(T.to_string(index=False))
    print(f"\nw: 事件级中位 {T.w_event.median():.2f} -> 整数对拟合中位 {T.w_fit.median():.2f}")
    print(f"残差<0.15 的基因占比 中位 {T.frac_fit_ok.median()*100:.0f}%")
    print(f"次优间隔<0.02（不可唯一确定）的基因占比 中位 {T.frac_ambig.median()*100:.0f}%")
    print(f"ca≠cb（两个克隆不一致）的基因占比 中位 {T.pct_diff.median()*100:.0f}%")

if __name__=="__main__": main()
