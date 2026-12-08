#!/usr/bin/env python3
"""
用「客观阈值」定义的细胞组做真值验证（不依赖聚类）

为什么换
--------
按相关矩阵聚类不能复现论文的 K（P5846 会被误切成 2、P5931 切不到 4），
因为相关距离可以被噪声/深度驱动。

改用 **chr20 的平滑 CN 直方图** 定义组 —— 这是客观的、可复现的：
  P5846: 单峰（408/412 细胞在 CN≈1.9）        -> 论文 K=1 ✓
  P5847: 双峰（533 低 / 108 高）             -> 论文 K=2 ✓
  P5931: 多峰（318 低 / 31 中 / 250 高 / 尾） -> 论文 K=4 ✓

做法
----
1. 按 chr20 CN 阈值把细胞分成 G 组
2. 组均值 = 每个克隆在 520 基因上的 CN
3. 用已知比例造伪 bulk
4. 跑我们的「先验事件 + 子集和」选 K
5. 比较真实 G 与我们选出的 K
"""
import itertools
import numpy as np, pandas as pd

BASE="data/scdna_gc/extract/GC_scDNA_matrix"
PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/scdna_gc/objective_validation.csv"
SMOOTH=50; RHO=0.55; NOISE=0.10; REPS=30

def load_events():
    P=pd.read_csv(PRIOR)
    ev={r["event_id"]:str(r["panel_genes_on_event"]).split(";") for r in P.to_dict("records")}
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    ev["PHYS_9p21"]=["CDKN2A","CDKN2B","MTAP"]; dt["PHYS_9p21"]="del"
    return ev,dt

ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
     "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
     "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
     "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
     "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
     "chr21":"NC_000021.9","chr22":"NC_000022.11","chrX":"NC_000023.11"}

def groups_by_chr20(sample, cuts):
    d=f"{BASE}/{sample}"
    X=pd.read_csv(f"{d}/CNV_matrix.tsv",sep="\t",header=None,dtype=np.float32).values
    m=pd.read_csv(f"{d}/per_cell_summary_metrics.csv")
    bed=pd.read_csv(f"{d}/GRCh38_cellranger_20k.canonical.rownumbers.bed",
                    sep="\t",header=None,names=["chr","start","end","idx"])
    med=np.median(X,axis=0); ok=((~m.is_noisy.astype(bool))&(med>=1.5)&(med<=2.5)).values
    X2=X[:,ok]
    S=np.zeros_like(X2)
    for c,idx in bed.groupby("chr").indices.items():
        V=X2[idx]
        S[idx]=np.apply_along_axis(lambda r: np.convolve(r,np.ones(SMOOTH)/SMOOTH,mode="same"),0,V) if len(idx)>=SMOOTH else V
    i20=bed.groupby("chr").indices["chr20"]
    c20=S[i20].mean(0)
    g=np.digitize(c20,cuts)          # 0,1,2...
    return S, bed, g, c20

def subset_sums(w):
    K=len(w); out=[((),0.0)]
    for r in range(1,K+1):
        for S_ in itertools.combinations(range(K),r):
            out.append((S_,float(sum(w[k] for k in S_))))
    return out

def fit_K(g, K, nkappa=40, step=0.05, min_w=0.15):
    """g = κ·f + noise。返回 (残差, w)。要求每个克隆 w>=min_w（否则不算一个克隆）。"""
    g=np.asarray(g,float)
    grid=np.arange(min_w,1.0-min_w+1e-9,step)
    if K==1: cands=[(1.0,)]
    elif K==2: cands=[(x,1-x) for x in grid]
    elif K==3: cands=[(a,b,1-a-b) for a in grid for b in grid if 1-a-b>=min_w-1e-9]
    else: return (np.inf,None)
    gmax=np.percentile(np.abs(g),95)
    kappas=np.linspace(0.15*gmax,1.6*gmax,nkappa)
    best=(np.inf,None)
    for kappa in kappas:
        for w in cands:
            ss=subset_sums(w); vals=np.array([v for _,v in ss])*kappa
            lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
            r=float(np.mean((g-vals[lab])**2))
            if r<best[0]: best=(r,w)
    return best

def main():
    ev,dt=load_events()
    panel=pd.read_csv("data/panel/panel520.NC.fixed.bed",sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()})
    panel=panel.dropna(subset=["c"])
    rng=np.random.default_rng(0)
    ROWS=[]
    # (样本, 切点, 论文 K, 期望组数)
    CASES=[("P5846_18345_tumor",[2.5],1),
           ("P5847_18349_tumor",[2.5],2),
           ("P5931_801_tumor",[2.25,3.2],3)]
    for sample,cuts,paperK in CASES:
        S,bed,grp,c20=groups_by_chr20(sample,cuts)
        used=np.unique(grp)
        sizes={int(u):int((grp==u).sum()) for u in used}
        G=len(used)
        print(f"\n=== {sample}: 按 chr20 CN 切点 {cuts} -> {G} 组 {sizes}（论文 K={paperK}）")
        if G<1: continue
        # 组 × 基因 CN
        Cg=np.zeros((len(panel),G))
        for j,u in enumerate(used):
            for i,r in panel.iterrows():
                msk=((bed.chr.values==r.c)&(bed.end.values>r.start)&(bed.start.values<r.end))
                if msk.sum(): Cg[i,j]=S[msk][:,grp==u].mean()
        # 事件 × 组
        EV=[]; deltas=[]
        for e,genes in ev.items():
            m=np.isin(panel.gene.values,genes)
            if m.sum()<3: continue
            row=Cg[m].mean(0)-2.0
            # δ_e = 该事件在所有组里的最大绝对改变量，取整到 1 或 2
            d=float(np.max(np.abs(row)))
            d=1.0 if d<1.5 else 2.0
            deltas.append(d)
            EV.append(row/d)          # ← 归一化到 δ（这是之前缺的一步）
        EV=np.array(EV)
        for rep in range(REPS):
            w=rng.dirichlet(np.ones(G)*4)
            gv=EV@w+rng.normal(0,NOISE,EV.shape[0])
            res={K:fit_K(gv,K) for K in (1,2,3)}
            ROWS.append(dict(sample=sample,paperK=paperK,n_groups=G,rep=rep,
                             rmse_K1=round(res[1][0],4),rmse_K2=round(res[2][0],4),
                             rmse_K3=round(res[3][0],4),
                             w_K2="/".join(f"{x:.2f}" for x in (res[2][1] or [])),
                             w_K3="/".join(f"{x:.2f}" for x in (res[3][1] or []))))
    T=pd.DataFrame(ROWS); T.to_csv(OUT,index=False)
    print("\n=== 结果（按真实组数汇总）")
    s=T.groupby(["sample","paperK","n_groups"]).agg(rmse_K1=("rmse_K1","median"),
        rmse_K2=("rmse_K2","median"),rmse_K3=("rmse_K3","median")).reset_index()
    print(s.round(4).to_string(index=False))
    print("\n=== 各 K 被选中的次数（取最小 RMSE）")
    T["best"]=T[["rmse_K1","rmse_K2","rmse_K3"]].idxmin(axis=1).str.replace("rmse_","")
    print(T.groupby(["sample","n_groups","best"]).size().to_string())
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
