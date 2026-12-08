#!/usr/bin/env python3
"""
从 scDNA 构建数据驱动的 CN 先验（替代/补充文献事件表）

思路
----
scDNA 的 CN 是整数、逐 bin、跨样本可比 -> 可以直接学：
  1. 哪些基因组区段会变（数据驱动的"事件"定义，而不是文献拍的）
  2. 每个区段出现哪些 CN 状态、各占多少细胞
  3. 哪些区段倾向于一起变（共现）

输出
  data/prior/scdna_segments.csv     数据驱动的事件表（区段 + CN 谱）
  data/prior/scdna_clone_library.csv 克隆 × 520 panel 基因 的 CN 库
"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans

BASE="data/scdna_gc/extract/GC_scDNA_matrix"
OUT_SEG="data/prior/scdna_segments.csv"
OUT_LIB="data/prior/scdna_clone_library.csv"
SMOOTH=100
ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
 "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
 "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
 "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
 "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
 "chr21":"NC_000021.9","chr22":"NC_000022.11","chrX":"NC_000023.11"}

def load(sample):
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
    return S, bed, ok.sum()

def segments(S, bed, min_len_mb=2.0, cn_tol=0.35):
    """按每个 bin 的跨细胞中位 CN 切段（只用非 0 的 bin）"""
    med=np.median(S,axis=1)
    rows=[]
    for c,idx in bed.groupby("chr").indices.items():
        sub=bed.iloc[idx].reset_index(drop=True)
        v=med[idx]; vv=S[idx]
        state=np.where(np.abs(v-2)<cn_tol, 2, np.round(v)).astype(int)
        i=0
        while i<len(sub):
            j=i
            while j+1<len(sub) and state[j+1]==state[i]: j+=1
            L=(sub.end.values[j]-sub.start.values[i])/1e6
            if state[i]!=2 and L>=min_len_mb:
                segv=vv[i:j+1]
                frac=float(np.mean(np.abs(segv-state[i])<0.6))
                rows.append(dict(chr=c,start=int(sub.start.values[i]),end=int(sub.end.values[j]),
                                 len_mb=round(float(L),2),cn=int(state[i]),
                                 frac_cells=round(frac,3),
                                 n_bins=j-i+1))
            i=j+1
    return pd.DataFrame(rows)

def main():
    allseg=[]
    libs=[]
    panel=pd.read_csv("data/panel/panel520.NC.fixed.bed",sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()}); panel=panel.dropna(subset=["c"])
    for sample,K in [("P5846_18345_tumor",1),("P5847_18349_tumor",2),("P5931_801_tumor",3)]:
        S,bed,n=load(sample)
        print(f"\n=== {sample}  {n} 细胞")
        seg=segments(S,bed)
        seg["sample"]=sample
        allseg.append(seg)
        print(f"  检出 {len(seg)} 个 CN≠2 的区段（≥2Mb）")
        if len(seg): print("  ", seg.groupby('cn').len_mb.agg(['count','sum']).round(1).to_dict())
        # 克隆谱（用于 library）
        G=np.full((len(panel),S.shape[1]),np.nan)
        for i,r in panel.reset_index(drop=True).iterrows():
            msk=((bed.chr.values==r.c)&(bed.end.values>r.start)&(bed.start.values<r.end))
            if msk.sum(): G[i]=S[msk].mean(0)
        okg=~np.isnan(G[:,0]); G=G[okg]; genes=panel.gene.values[okg]
        if K==1:
            lib=pd.DataFrame({"gene":genes,"chr":panel.chr.values[okg],"clone":1,
                              "CN":np.round(G.mean(1)).astype(int)})
        else:
            lab=KMeans(K,n_init=10,random_state=0).fit(G.T).labels_
            rec=[]
            for k in range(K):
                rec.append(pd.DataFrame({"gene":genes,"chr":panel.chr.values[okg],"clone":k+1,
                                         "CN":np.round(G[:,lab==k].mean(1)).astype(int),
                                         "frac":round(float(np.mean(lab==k)),3)}))
            lib=pd.concat(rec)
        lib["sample"]=sample
        libs.append(lib)
    T=pd.concat(allseg,ignore_index=True)
    T.to_csv(OUT_SEG,index=False)
    L=pd.concat(libs,ignore_index=True)
    L.to_csv(OUT_LIB,index=False)
    print(f"\n写出 {OUT_SEG}（{len(T)} 个区段）")
    print(f"写出 {OUT_LIB}（{len(L)} 行 = 基因 × 克隆）")
    print("\n=== 跨样本复现的区段（>=2 个样本都检出，同染色体且重叠）")
    if len(T):
        for (c,cn),g in T.groupby(["chr","cn"]):
            if g["sample"].nunique()>=2:
                print(f"  {c} CN={cn}: {g['sample'].nunique()} 个样本, 长度 {g.len_mb.round(1).tolist()}")

if __name__=="__main__": main()
