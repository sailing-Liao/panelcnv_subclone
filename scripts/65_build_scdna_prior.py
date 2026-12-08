#!/usr/bin/env python3
"""
从 scDNA 构建数据驱动的 CN 先验表

与文献先验的区别
----------------
文献先验：44 个事件，只有"区域 + 方向"，没有频率、没有 CN 幅度、没有携带比例
scDNA 先验：
  - 区域：数据里真实出现的区段
  - CN 状态：整数（1=缺失，3=获得）
  - **携带比例**：有多少细胞带这个事件（直接是 f 的先验！）

输出 data/prior/scdna_prior.csv
"""
import numpy as np, pandas as pd

BASE="data/scdna_gc/extract/GC_scDNA_matrix"; SMOOTH=100
OUT="data/prior/scdna_prior.csv"
MIN_MB=3.0; F_LO=0.10; F_HI=0.90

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
    return S,bed,int(ok.sum())

def segments(S,bed):
    f_hi=np.mean(S>2.6,axis=1); f_lo=np.mean(S<1.4,axis=1)
    sub=((f_hi>F_LO)&(f_hi<F_HI))|((f_lo>F_LO)&(f_lo<F_HI))
    rows=[]
    for c,idx in bed.groupby("chr").indices.items():
        if c in ("chrX","chrY"): continue          # 性染色体单独处理
        m=sub[idx]; b=bed.iloc[idx].reset_index(drop=True)
        i=0
        while i<len(m):
            if not m[i]: i+=1; continue
            j=i
            while j+1<len(m) and m[j+1]: j+=1
            L=(b.end.values[j]-b.start.values[i])/1e6
            if L>=MIN_MB:
                fh=float(f_hi[idx][i:j+1].mean()); fl=float(f_lo[idx][i:j+1].mean())
                cn=3 if fh>fl else 1
                rows.append(dict(chr=c,start=int(b.start.values[i]),end=int(b.end.values[j]),
                                 len_mb=round(float(L),2),cn=cn,
                                 frac=round(fh if cn==3 else fl,3),n_bins=j-i+1))
            i=j+1
    return pd.DataFrame(rows)

def main():
    out=[]
    for sample in ["P5846_18345_tumor","P5847_18349_tumor","P5931_801_tumor"]:
        S,bed,n=load(sample)
        seg=segments(S,bed)
        seg["sample"]=sample; seg["n_cells"]=n
        out.append(seg)
        print(f"\n=== {sample}（{n} 细胞）：{len(seg)} 个区段 ≥{MIN_MB}Mb")
        if len(seg):
            for r in seg.sort_values("len_mb",ascending=False).itertuples():
                print(f"  {r.chr}:{r.start/1e6:6.1f}-{r.end/1e6:6.1f}Mb  {r.len_mb:6.1f}Mb  "
                      f"CN={r.cn}  携带 {r.frac*100:4.1f}% 细胞")
    T=pd.concat(out,ignore_index=True)
    T.to_csv(OUT,index=False)
    print(f"\n写出 {OUT}（{len(T)} 行）")
    # 跨样本复现
    print("\n=== 在 ≥2 个样本里出现的区段")
    for c in T.chr.unique():
        sub=T[T.chr==c]
        for cn in (1,3):
            x=sub[sub.cn==cn]
            if x["sample"].nunique()>=2:
                print(f"  {c} CN={cn}: {x['sample'].nunique()} 样本, 携带比例 "
                      f"{[f'{v:.2f}' for v in x.frac]}")

if __name__=="__main__": main()
