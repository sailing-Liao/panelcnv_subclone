#!/usr/bin/env python3
"""
逐基因解克隆 CN 对 (ca, cb) —— 用户方案的正确实现

    观测:  c̄ = w·ca + (1−w)·cb          ca, cb ∈ {0..C} 整数
    c̄ = [2^r·D − 2(1−ρ)] / ρ,            D = 2(1−ρ) + ρ·c_med

w 取自事件级拟合（先验 18%），ρ 取自 BAF-LOH，c_med 在 {2,2.5,3,3.5} 里选。

与之前"4 水平模型"的区别（这是之前失败的原因）
    4 水平只允许：dose = f·δ，δ 单一取值。它表达不了 ca=3 且 cb=4 这种
    "两个克隆各自不同 CN" 的情况。而 (ca,cb) 整数对可以。

标注
    fit_quality : ok / ambiguous(次优<0.02) / high_amp(c̄>12，超出网格)
输出
    data/panel27/clone_cn_per_gene.csv
    data/panel27/clone_cn_summary.csv
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT_G="data/panel27/clone_cn_per_gene.csv"; OUT_S="data/panel27/clone_cn_summary.csv"
C=8; HIGH=12.0

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    rho_map=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    pairs=np.array([(a,b) for a in range(C+1) for b in range(C+1)],float)
    genes=[]; summ=[]
    for s,d in R.groupby("sample"):
        rho=rho_map.get(s,np.nan)
        if not np.isfinite(rho) or s not in ak.index: continue
        w=float(ak.loc[s,"w"]); w=min(max(w,0.15),0.85)
        dev=d.r.values-np.median(d.r.values)
        best=None
        for cmed in (2.0,2.5,3.0,3.5):
            D=2*(1-rho)+rho*cmed
            cbar=(2**dev*D-2*(1-rho))/rho
            ok=np.abs(cbar)<=HIGH
            cen=w*pairs[:,0]+(1-w)*pairs[:,1]
            dif=np.abs(cbar[ok][:,None]-cen[None,:])
            j=np.argmin(dif,axis=1); resid=cbar[ok]-cen[j]
            rmse=float(np.sqrt(np.mean(resid**2)))
            if best is None or rmse<best[0]: best=(rmse,cmed,cbar,ok,j,dif)
        rmse,cmed,cbar,ok,j,dif=best
        ds=np.sort(dif,axis=1)
        amb_full=np.zeros(len(d),bool)
        amb_full[ok]=(ds[:,1]-ds[:,0])<0.02
        ca=np.full(len(d),-1); cb=np.full(len(d),-1); resid=np.full(len(d),np.nan)
        ca[ok]=pairs[j,0]; cb[ok]=pairs[j,1]; resid[ok]=cbar[ok]-(w*pairs[j,0]+(1-w)*pairs[j,1])
        g=d[["sample","gene","chr","start","r","count_T","count_N"]].copy()
        g["w"]=round(w,3); g["c_med"]=cmed; g["cbar"]=np.round(cbar,2)
        g["ca"]=ca.astype(int); g["cb"]=cb.astype(int)
        g["resid"]=np.round(resid,3)
        q=np.where(~ok,"high_amp",np.where(amb_full,"ambiguous","ok"))
        g["fit_quality"]=q
        genes.append(g)
        okm=ok
        summ.append(dict(sample=s,rho=round(rho,3),w=round(w,3),c_med=cmed,
                         n_genes=int(okm.sum()),
                         rmse=round(rmse,3),
                         pct_ok=round(float(np.mean(q=="ok")),3),
                         pct_ambiguous=round(float(np.mean(q=="ambiguous")),3),
                         pct_high_amp=round(float(np.mean(q=="high_amp")),3),
                         pct_ca_ne_cb=round(float(np.mean(ca[ok]!=cb[ok])),3),
                         pct_both2=round(float(np.mean((ca[ok]==2)&(cb[ok]==2))),3)))
    G=pd.concat(genes,ignore_index=True); S=pd.DataFrame(summ)
    G.to_csv(OUT_G,index=False); S.to_csv(OUT_S,index=False)
    print(S.to_string(index=False))
    print(f"\n唯一确定(ok) 中位 {S.pct_ok.median()*100:.0f}%  模糊 {S.pct_ambiguous.median()*100:.0f}%  "
          f"高扩增 {S.pct_high_amp.median()*100:.0f}%")
    print(f"ca≠cb 中位 {S.pct_ca_ne_cb.median()*100:.0f}%   两克隆都=2 中位 {S.pct_both2.median()*100:.0f}%")
    print(f"逐基因表 {len(G)} 行 -> {OUT_G}")

if __name__=="__main__": main()
