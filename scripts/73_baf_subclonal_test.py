#!/usr/bin/env python3
"""
用 SNP 级 BAF 做「亚克隆检验」——不依赖总 CN 的精度

想法
----
若某区域是单克隆、总 CN=C、纯度=ρ，则杂合 SNP 的 BAF 只能取
    p_b = [(1-ρ) + ρ·b] / [(1-ρ)·2 + ρ·C],   b=0..C
加上 binomial 噪声（深度 n）。
若观测到的 BAF 系统性地偏离这些值 -> 该区域是亚克隆（不同克隆的 C 不同）。

统计量
  对每个 SNP，算 z = (观测BAF - 最近理论峰) / binomial_SE
  单克隆 -> z 的方差 ≈ 1
  亚克隆 -> z 的方差 >> 1（峰位错开）
逐基因汇总 z² 的均值，再逐样本统计「亚克隆基因」比例。

输出 data/panel27/baf_subclonal.csv
"""
import numpy as np, pandas as pd

B="data/external/baf_sites_27.tsv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; OUT="data/panel27/baf_subclonal.csv"
MIN_SNP=5; MIN_DEPTH=50

def peaks(rho,C):
    C=int(C)
    return np.array([((1-rho)+rho*b)/((1-rho)*2+rho*C) for b in range(C+1)])

def main():
    baf=pd.read_csv(B,sep="\t")
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"}); R=R[R.flag=="ok"]
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); Cv=2.0+(2**dev-1)*2.0/Rp
        cn=dict(zip(d.gene.values,Cv))
        x=baf[(baf["sample"]==s)&(baf.depth>=MIN_DEPTH)]
        for g,gg in x.groupby("gene"):
            if g not in cn or len(gg)<MIN_SNP: continue
            C=int(np.clip(np.round(cn[g]),1,6))
            P=peaks(Rp,C)
            p=gg.tumor_baf.values; n=gg.depth.values
            se=np.sqrt(p*(1-p)/n)
            zd=(p[:,None]-P[None,:])/np.maximum(se[:,None],0.01)
            zmin=np.min(np.abs(zd),axis=1)
            rows.append(dict(sample=s,gene=g,CN=round(cn[g],2),Cint=C,n_snp=len(gg),
                             z2=float(np.mean(zmin**2)),z_med=float(np.median(zmin)),
                             baf_dev=float(np.median(np.abs(p-0.5)))))
    T=pd.DataFrame(rows)
    T.to_csv(OUT,index=False)
    print(f"基因级记录: {len(T)}")
    print()
    # 逐样本汇总
    S=T.groupby("sample").agg(n_genes=("z2","size"),z2_med=("z2","median"),
                              frac_sub=("z2",lambda x: float(np.mean(x>4.0))),
                              baf_dev=("baf_dev","median")).reset_index()
    K=pd.read_csv("data/panel27/K_within_event.csv")[["sample","K_bic","rho"]]
    S=S.merge(K,on="sample",how="left")
    print("=== 逐样本：z²的中位 与 亚克隆基因比例（z²>4）")
    print(S.round(3).to_string(index=False))
    print()
    print("=== 与 K / rho 的相关")
    for c in ["z2_med","frac_sub","baf_dev"]:
        print(f"  {c:<10s} vs K: {S[c].corr(S.K_bic):+.3f}   vs rho: {S[c].corr(S.rho):+.3f}")
    print()
    print("=== 分 K")
    for k in sorted(S.K_bic.dropna().unique()):
        x=S[S.K_bic==k]
        print(f"  K={k}: z2中位 {x.z2_med.median():.2f}  亚克隆比例 {x.frac_sub.median()*100:.1f}%")
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
