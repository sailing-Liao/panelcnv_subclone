#!/usr/bin/env python3
"""
A+B 的公平版：所有 K 用同一套权重网格（步长 0.10，最小克隆 0.10），加 BIC

BIC = n·ln(MSE) + p·ln(n),  p = K（K-1 个 w + 1 个 κ）
"""
import itertools, numpy as np, pandas as pd

SEG="data/prior/scdna_prior.csv"; PANEL="data/panel/panel520.NC.fixed.bed"
RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
OUT="data/panel27/AB_uniform_k.csv"
ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
 "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
 "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
 "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
 "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
 "chr21":"NC_000021.9","chr22":"NC_000022.11"}
STEP=0.10; MINW=0.10; KMAX=6; SIG_PRIOR=0.25

def build_events():
    T=pd.read_csv(SEG)
    panel=pd.read_csv(PANEL,sep="\t",header=None,names=["chr","start","end","gene"])
    panel["c"]=panel.chr.map({v:k for k,v in ACC.items()}); panel=panel.dropna(subset=["c"])
    ev=[]
    for (c,cn),g in T.groupby(["chr","cn"]):
        cur=None
        for r in g.sort_values("start").itertuples():
            if cur and r.start<=cur["end"]:
                cur["end"]=max(cur["end"],r.end); cur["fr"].append(r.frac)
            else:
                if cur: ev.append(cur)
                cur=dict(chr=c,start=r.start,end=r.end,cn=cn,fr=[r.frac])
        if cur: ev.append(cur)
    rows=[]
    for i,e in enumerate(ev):
        g=panel[(panel.c==e["chr"])&(panel.start<e["end"])&(panel.end>e["start"])].gene.tolist()
        if len(g)<2: continue
        rows.append(dict(event_id=f"SC{i+1:02d}",chr=e["chr"],cn=e["cn"],
                         frac=round(float(np.median(e["fr"])),3),genes=";".join(g),n=len(g)))
    return pd.DataFrame(rows)

def compositions(K):
    """所有和为 1、每份 >=MINW、步长 STEP 的权重向量"""
    n=int(round((1-K*MINW)/STEP))
    out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[MINW+STEP*x for x in c]
        last=1-sum(w)
        if last>=MINW-1e-9: out.append(tuple(w+[round(last,6)]))
    return out

def subset_sums(w):
    K=len(w); out=[((),0.0)]
    for r in range(1,K+1):
        for S in itertools.combinations(range(K),r): out.append((S,float(sum(w[k] for k in S))))
    return out

def fit(g,fp,K,comps):
    if K>len(g): return None
    gmax=np.percentile(np.abs(g),95); kappas=np.linspace(0.3*gmax,1.6*gmax,14)
    best=None
    for kappa in kappas:
        for w in comps:
            ss=subset_sums(w); base=np.array([v for _,v in ss])
            vals=base*kappa
            lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
            mse=float(np.mean((g-vals[lab])**2))
            fe=base[lab]
            pen=float(np.mean((fe-fp)**2))/(2*SIG_PRIOR**2)*0.02
            sc=mse+pen
            if best is None or sc<best[0]: best=(sc,w,kappa,mse)
    return best

def main():
    E=build_events()
    print(f"事件表 {len(E)} 个（scDNA 合并后）")
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"}); R=R[R.flag=="ok"]
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    comps={K:compositions(K) for K in range(1,KMAX+1)}
    print("每 K 的权重组合数:", {K:len(v) for K,v in comps.items()})
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        base=float(d.r.median()); gd=dict(zip(d.gene,d.r))
        g=[];fp=[]
        for r in E.itertuples():
            gs=[x for x in r.genes.split(";") if x in gd]
            if len(gs)<2: continue
            dev=float(np.mean([gd[x] for x in gs])-base)
            if abs(dev)<0.03: continue
            sign=1.0 if dev>0 else -1.0
            g.append((2**dev-1)/(abs(r.cn-2)*sign)); fp.append(r.frac)
        if len(g)<4: continue
        g=np.array(g); fp=np.array(fp); n=len(g)
        rec=dict(sample=s,rho=round(Rp,3),n_events=n)
        bic={}
        for K in range(1,KMAX+1):
            r_=fit(g,fp,K,comps[K])
            if r_ is None: continue
            mse=r_[3]
            b=n*np.log(max(mse,1e-12))+K*np.log(n)
            bic[K]=b
            rec[f"mse_K{K}"]=round(mse,5); rec[f"bic_K{K}"]=round(b,2)
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in r_[1])
        if bic:
            rec["K_bic"]=min(bic,key=bic.get)
            rec["w_bic"]=rec[f"w_K{rec['K_bic']}"]
        rows.append(rec)
    T=pd.DataFrame(rows)
    T.to_csv(OUT,index=False)
    print("\n=== BIC 选出的 K")
    print(T.K_bic.value_counts().sort_index().to_dict())
    print()
    cols=["sample","n_events","K_bic","w_bic"]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
