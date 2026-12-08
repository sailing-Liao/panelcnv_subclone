#!/usr/bin/env python3
"""
A+B：用 scDNA 区段当事件表（A）+ 携带比例当 f 的弱先验（B）
K 放开到 1..6

弱先验的含义（按你的要求）
  scDNA 只说明"这个 CN 组合存在"，**不说明我们的样本里也是这个比例**。
  所以 frac 只作为 f 的**弱先验**（σ=0.25 的高斯），绝不硬约束。

输出: data/panel27/A_plus_B.csv, A_plus_B_detail.csv
"""
import itertools, numpy as np, pandas as pd

SEG="data/prior/scdna_prior.csv"; PANEL="data/panel/panel520.NC.fixed.bed"
RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
OUT="data/panel27/A_plus_B.csv"; OUTD="data/panel27/A_plus_B_detail.csv"
ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
 "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
 "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
 "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
 "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
 "chr21":"NC_000021.9","chr22":"NC_000022.11"}
SIG_PRIOR=0.25; KMAX=6

def build_events():
    """把 scDNA 区段合并成规范事件表：同染色体、同 CN、相互重叠的合并"""
    T=pd.read_csv(SEG)
    panel=pd.read_csv(PANEL,sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()}); panel=panel.dropna(subset=["c"])
    ev=[]
    for (c,cn),g in T.groupby(["chr","cn"]):
        g=g.sort_values("start")
        cur=None
        for r in g.itertuples():
            if cur and r.start <= cur["end"]:
                cur["end"]=max(cur["end"],r.end); cur["fr"].append(r.frac)
            else:
                if cur: ev.append(cur)
                cur=dict(chr=c,start=r.start,end=r.end,cn=cn,fr=[r.frac])
        if cur: ev.append(cur)
    rows=[]
    for i,e in enumerate(ev):
        g=panel[(panel.c==e["chr"])&(panel.start<e["end"])&(panel.end>e["start"])].gene.tolist()
        if len(g)<2: continue
        rows.append(dict(event_id=f"SC{i+1:02d}",chr=e["chr"],start=e["start"],end=e["end"],
                         cn=e["cn"],frac=round(float(np.median(e["fr"])),3),genes=";".join(g),
                         n_genes=len(g)))
    return pd.DataFrame(rows)

def subset_sums(w):
    K=len(w); out=[((),0.0)]
    for r in range(1,K+1):
        for S in itertools.combinations(range(K),r):
            out.append((S,float(sum(w[k] for k in S))))
    return out

def fit(g, frac_prior, K, step=0.05):
    """g = κ·δ·f；f 的弱先验来自 scDNA 的 frac。返回 (score, w, kappa, mse)"""
    if K>len(g): return None
    grid=np.arange(0.05,0.96,step)
    if K==1: cands=[(1.0,)]
    elif K==2: cands=[(x,1-x) for x in grid]
    elif K==3: cands=[(a,b,1-a-b) for a in grid for b in grid if 1-a-b>=0.05]
    elif K==4: cands=[(a,b,c,1-a-b-c) for a in np.arange(0.05,0.86,0.15)
              for b in np.arange(0.05,0.86,0.15) for c in np.arange(0.05,0.86,0.15)
              if 1-a-b-c>=0.05]
    else:
        cands=[w for w in itertools.product(np.arange(0.05,0.86,0.20),repeat=K)
               if abs(sum(w)-1)<1e-9]
        if not cands: cands=[tuple([1.0/K]*K)]
    gmax=np.percentile(np.abs(g),95); kappas=np.linspace(0.1*gmax,1.8*gmax,25)
    best=None
    for kappa in kappas:
        for w in cands:
            ss=subset_sums(w); base=np.array([v for _,v in ss])
            vals=base*kappa
            lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
            mse=float(np.mean((g-vals[lab])**2))
            # 弱先验：每个事件被分配的 f 与 scDNA frac 的差（σ 大，权重小）
            fe=base[lab]                       # 每个事件的 f
            pen=float(np.mean((fe-frac_prior)**2))/(2*SIG_PRIOR**2)*0.02
            sc=mse+pen
            if best is None or sc<best[0]: best=(sc,w,kappa,mse)
    return best

def main():
    E=build_events()
    print(f"=== scDNA 事件表：{len(E)} 个（合并后，≥2 个 panel 基因）")
    print(E[["event_id","chr","start","end","cn","frac","n_genes"]].to_string(index=False))
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"]
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    rows=[]; det=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        base=float(d.r.median()); gd=dict(zip(d.gene,d.r))
        g=[]; fp=[]; used=[]
        for r in E.itertuples():
            gs=[x for x in r.genes.split(";") if x in gd]
            if len(gs)<2: continue
            dev=float(np.mean([gd[x] for x in gs])-base)
            if abs(dev)<0.03: continue          # 只看有信号的
            sign=1.0 if dev>0 else -1.0
            delta=abs(r.cn-2)*sign
            g.append((2**dev-1)/delta); fp.append(r.frac); used.append(r.event_id)
        if len(g)<4: continue
        g=np.array(g); fp=np.array(fp)
        res={}
        for K in range(1,KMAX+1):
            r_=fit(g,fp,K)
            if r_: res[K]=r_
        if not res: continue
        bestK=min(res,key=lambda k:res[k][3])
        w=res[bestK][1]
        rec=dict(sample=s,rho=round(Rp,3),n_events=len(g),K=bestK,
                 mse=round(res[bestK][3],4))
        for k in sorted(res):
            rec[f"mse_K{k}"]=round(res[k][3],5)
            rec[f"w_K{k}"]="/".join(f"{x:.2f}" for x in res[k][1])
        rows.append(rec)
        det.append(dict(sample=s,K=bestK,events=";".join(used),
                        w=[round(x,3) for x in w]))
    T=pd.DataFrame(rows).sort_values("mse")
    T.to_csv(OUT,index=False); pd.DataFrame(det).to_csv(OUTD,index=False)
    print("\n=== 27 例：A+B 拟合")
    cols=[c for c in ["sample","rho","n_events","K","mse","w"] if c in T]
    print(T[cols].to_string(index=False))
    print(f"\nK 分布: {T.K.value_counts().sort_index().to_dict()}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
