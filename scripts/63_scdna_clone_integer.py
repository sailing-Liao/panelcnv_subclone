#!/usr/bin/env python3
"""
搞清楚 scDNA 数据的性质：整数 CN -> 平滑 -> 克隆谱是否整数

关键结论（本轮）
  1. CNV_matrix 的值严格是整数（Cell Ranger DNA 的 HMM 状态调用，每 20kb bin 一个）
  2. 单 bin 噪声很大（每 ~13kb 就变一次），必须平滑
  3. 之前"部分扩增 3.12"不是真的部分扩增，而是 **不同整数 CN 的细胞混合**
     GNAS 例子：349 个细胞 CN=2、255 个 CN=3、40 个 CN=4 -> 均值 2.52
  4. 2 Mb 平滑 + 聚类后，克隆谱几乎整数（偏离 0.04）

输出: data/scdna_gc/<sample>_clone_integer.csv
"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans

BASE="data/scdna_gc/extract/GC_scDNA_matrix"
ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
 "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
 "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
 "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
 "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
 "chr21":"NC_000021.9","chr22":"NC_000022.11","chrX":"NC_000023.11"}
SMOOTH=100   # 2 Mb

def process(sample):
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
    panel=pd.read_csv("data/panel/panel520.NC.fixed.bed",sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()}); panel=panel.dropna(subset=["c"])
    G=np.full((len(panel),S.shape[1]),np.nan)
    for i,r in panel.reset_index(drop=True).iterrows():
        msk=((bed.chr.values==r.c)&(bed.end.values>r.start)&(bed.start.values<r.end))
        if msk.sum(): G[i]=S[msk].mean(0)
    okg=~np.isnan(G[:,0]); G=G[okg]; genes=panel.gene.values[okg]
    out=[]
    for K in range(1,6):
        if K==1:
            lab=np.zeros(G.shape[1],int); prof=G.mean(1,keepdims=True)
        else:
            lab=KMeans(K,n_init=10,random_state=0).fit(G.T).labels_
            prof=np.array([G[:,lab==k].mean(1) for k in range(K)]).T
        dev=float(np.mean(np.abs(prof-np.round(prof))))
        sizes=np.bincount(lab)
        out.append(dict(sample=sample,K=K,sizes=sizes.tolist(),
                        min_frac=round(float(sizes.min()/len(lab)),3),
                        int_dev=round(dev,3)))
    return pd.DataFrame(out), genes, G, lab

if __name__=="__main__":
    rows=[]
    for s in ["P5846_18345_tumor","P5847_18349_tumor","P5931_801_tumor"]:
        T,genes,G,lab=process(s)
        print(f"\n=== {s}")
        print(T.to_string(index=False))
        rows.append(T)
    pd.concat(rows).to_csv("data/scdna_gc/clone_integer_check.csv",index=False)
    print("\n写出 data/scdna_gc/clone_integer_check.csv")
