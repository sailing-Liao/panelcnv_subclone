#!/usr/bin/env python3
"""
把 10X scDNA 的 20kb bin CN 矩阵映射到 520 panel 基因，并做克隆聚类

输入（已从 GC_scDNA_matrix.zip 解压到 data/scdna_gc/extract/）
  <sample>/CNV_matrix.tsv                       bins × cells，整数 CN
  <sample>/GRCh38_cellranger_20k.canonical.rownumbers.bed
  <sample>/per_cell_summary_metrics.csv         含 is_noisy / mean_ploidy
  <sample>/barcodes.txt

输出
  data/scdna_gc/<sample>_clone_gene_cn.csv     克隆 × 基因 的 CN
  data/scdna_gc/<sample>_clone_summary.csv     克隆大小与 QC

用法: /root/miniconda3/bin/python scripts/60_scdna_to_panel.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

BASE="data/scdna_gc/extract/GC_scDNA_matrix"
OUT="data/scdna_gc"
PANEL="data/panel/panel520.NC.fixed.bed"
SMOOTH=50            # 1 Mb

ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12",
     "chr4":"NC_000004.12","chr5":"NC_000005.10","chr6":"NC_000006.12",
     "chr7":"NC_000007.14","chr8":"NC_000008.11","chr9":"NC_000009.12",
     "chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
     "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10",
     "chr16":"NC_000016.10","chr17":"NC_000017.11","chr18":"NC_000018.10",
     "chr19":"NC_000019.10","chr20":"NC_000020.11","chr21":"NC_000021.9",
     "chr22":"NC_000022.11","chrX":"NC_000023.11","chrY":"NC_000024.10"}

def process(sample, kmax=4):
    d=f"{BASE}/{sample}"
    X=pd.read_csv(f"{d}/CNV_matrix.tsv",sep="\t",header=None,dtype=np.float32).values
    m=pd.read_csv(f"{d}/per_cell_summary_metrics.csv")
    bed=pd.read_csv(f"{d}/GRCh38_cellranger_20k.canonical.rownumbers.bed",
                    sep="\t",header=None,names=["chr","start","end","idx"])
    med=np.median(X,axis=0)
    ok=((~m.is_noisy.astype(bool))&(med>=1.5)&(med<=2.5)).values
    X2=X[:,ok]; bed=bed.copy()
    # 1 Mb 平滑
    S=np.zeros_like(X2)
    for c,idx in bed.groupby("chr").indices.items():
        V=X2[idx]
        if len(idx)>=SMOOTH:
            k=np.ones(SMOOTH)/SMOOTH
            S[idx]=np.apply_along_axis(lambda r: np.convolve(r,k,mode="same"),0,V)
        else: S[idx]=V
    sd=np.std(S,axis=1); keep=(sd>0.05)&(np.mean(S,axis=1)>0.5)
    Y=S[keep]; Yc=Y-Y.mean(1,keepdims=True)
    Yn=Yc/np.maximum(np.linalg.norm(Yc,axis=0,keepdims=True),1e-9)
    C=Yn.T@Yn; D=np.clip(1-C,0,None); np.fill_diagonal(D,0)
    Z=linkage(squareform(D,checks=False),method="average")
    best=(np.nan,None)
    for k in range(2,kmax+1):
        lab=fcluster(Z,k,criterion="maxclust")
        if len(set(lab))>1:
            s=silhouette_score(D,lab,metric="precomputed")
            if not np.isfinite(best[0]) or s>best[0]: best=(s,lab,k)
    sil,lab,K=best
    sizes=np.bincount(lab)[1:]
    # 克隆 × panel 基因
    panel=pd.read_csv(PANEL,sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()})
    panel=panel.dropna(subset=["c"])
    rows=[]
    for r in panel.itertuples():
        msk=((bed.chr.values==r.c)&(bed.end.values>r.start)&(bed.start.values<r.end))
        if msk.sum()==0: continue
        rec=dict(gene=r.gene, chr=r.c, start=int(r.start), n_bins=int(msk.sum()))
        for k in range(1,K+1):
            rec[f"clone{k}_CN"]=float(np.mean(S[msk][:,lab==k]))
        rows.append(rec)
    G=pd.DataFrame(rows)
    G.to_csv(f"{OUT}/{sample}_clone_gene_cn.csv",index=False)
    W=pd.DataFrame([dict(sample=sample,K=K,silhouette=round(float(sil),3),
                         clone=f"clone{k}",n_cells=int(n),
                         frac=round(float(n/len(lab)),3),
                         mean_ploidy=round(float(np.median(m[ok].mean_ploidy.values[lab==k])),2))
                    for k,n in enumerate(sizes, start=1)])
    W.to_csv(f"{OUT}/{sample}_clone_summary.csv",index=False)
    return G, W

def main():
    samples=[d for d in sorted(os.listdir(BASE)) if d.endswith("_tumor")]
    allW=[]
    for s in samples:
        print(f"\n=== {s}")
        G,W=process(s)
        print(W.to_string(index=False))
        print(f"  映射到 {len(G)} 个 panel 基因")
        allW.append(W)
    pd.concat(allW).to_csv(f"{OUT}/all_clone_summary.csv",index=False)
    print(f"\n写出 {OUT}/*_clone_gene_cn.csv 与 all_clone_summary.csv")

if __name__=="__main__": main()
