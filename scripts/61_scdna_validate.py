#!/usr/bin/env python3
"""
用 scDNA 的克隆结构做真值验证：伪 bulk -> 我们的方法 -> 对比

流程
  1. 从 scDNA 得到 克隆 × 520 基因 的 CN 与细胞比例
  2. 造伪 bulk：  c̄_g = Σ_k w_k·C_k,g
  3. 加噪声，转成 r
  4. 用我们的「先验事件 + 子集和」流程去拆
  5. 对比：恢复了几个克隆、比例差多少、树对不对

输出: data/scdna_gc/validation.csv
"""
import itertools
import numpy as np, pandas as pd

GC="data/scdna_gc"; PRIOR="data/prior/gastric_cnv_prior.csv"
RHO=0.55; NOISE=0.10; REPS=20
OUT="data/scdna_gc/validation.csv"

def load_events():
    P=pd.read_csv(PRIOR)
    ev={r["event_id"]:str(r["panel_genes_on_event"]).split(";") for r in P.to_dict("records")}
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    ev["PHYS_9p21"]=["CDKN2A","CDKN2B","MTAP"]; dt["PHYS_9p21"]="del"
    return ev,dt

def subset_sums(w):
    K=len(w); out=[((),0.0)]
    for r in range(1,K+1):
        for S in itertools.combinations(range(K),r):
            out.append((S,float(sum(w[k] for k in S))))
    return out

def fit_K(g, K, gmax=0.96, step=0.05):
    """返回 (残差, w, 归属)"""
    grid=np.arange(0.05,gmax,step)
    if K==2: cands=[(x,1-x) for x in grid]
    elif K==3: cands=[(a,b,1-a-b) for a in grid for b in grid if 1-a-b>=0.05]
    else: return (np.inf,None,None)
    best=(np.inf,None,None)
    for w in cands:
        ss=subset_sums(w); vals=np.array([v for _,v in ss])
        lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
        resid=float(np.mean((g-vals[lab])**2))
        if resid<best[0]: best=(resid,list(w),lab)
    return best

def main():
    ev,dt=load_events()
    rng=np.random.default_rng(0)
    rows=[]
    for sample in ["P5846_18345_tumor","P5847_18349_tumor","P5931_801_tumor"]:
        G=pd.read_csv(f"{GC}/{sample}_clone_gene_cn.csv")
        S=pd.read_csv(f"{GC}/{sample}_clone_summary.csv")
        cols=[c for c in G.columns if c.endswith("_CN")]
        K_true=len(cols)
        chord=np.array([float(s) for s in S.frac.values])     # 真实比例
        chord=chord/chord.sum()
        C=G[cols].values                                     # 基因 × 克隆
        # 事件偏差（真值）
        gvals=[]; names=[]
        for e,genes in ev.items():
            m=np.isin(G.gene.values,genes)
            if m.sum()<3: continue
            cbar=C[m].mean(0)                                # 每个克隆在该事件上的平均 CN
            # 事件在"混合肿瘤"里的携带比例 f：用 CN-2 的加权
            names.append(e); gvals.append(cbar-2.0)
        gn=np.array(gvals)                                   # (事件 × 克隆)
        for rep in range(REPS):
            w_true=rng.dirichlet(np.ones(K_true)*3)          # 随机混合比例
            gvec=gn@w_true                                    # 伪 bulk 的事件偏差
            gvec=gvec+rng.normal(0,NOISE,len(gvec))
            # 用我们的方法拟合 K=2 和 K=3
            res={}
            for K in (2,3):
                r,w,lab=fit_K(gvec,K)
                res[K]=(r,w)
            r2,r3=res[2][0],res[3][0]
            rows.append(dict(sample=sample,K_true=K_true,rep=rep,
                             w_true="/".join(f"{x:.2f}" for x in np.sort(w_true)[::-1]),
                             rmse_K2=round(r2,4),rmse_K3=round(r3,4),
                             better=("K3" if r3<r2*0.9 else ("K2" if r2<r3*0.9 else "相当"))))
    T=pd.DataFrame(rows)
    T.to_csv(OUT,index=False)
    print("=== 伪 bulk 验证：真 K 与拟合优度")
    s=T.groupby(["sample","K_true"]).agg(n=("rep","size"),rmse_K2=("rmse_K2","median"),
                                          rmse_K3=("rmse_K3","median")).reset_index()
    print(s.round(4).to_string(index=False))
    print()
    print("=== 每样本的 K 选择倾向")
    print(T.groupby(["sample","K_true","better"]).size().to_string())
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
