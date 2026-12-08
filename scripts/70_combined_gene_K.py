#!/usr/bin/env python3
"""
真正的「文献 + scDNA」合并先验 + 基因级似然选 K

模型
----
  事件 e 由合并先验定义（47 个），每个事件包含若干 panel 基因。
  给定 K 与树，事件 e 携带一个 clade 的一个 δ 改变：
        C_k(g) = 2 + δ·1[k ∈ clade]     （g ∈ e）
  基因级似然（520 个基因，不是 11 个事件均值）：
        logL = Σ_e max_s Σ_{g∈e} log N( c̄_g ; μ_{e,s}, σ_g )
  BIC = -2logL + p·log(n_genes),  p = (K-1) + log2(拓扑数)

输出 data/panel27/combined_gene_K.csv
"""
import itertools, numpy as np, pandas as pd

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; OUT="data/panel27/combined_gene_K.csv"
CMAX=5; SIG_FLOOR=0.08; MINCNT=2000; DELTAS=[-2,-1,1,2]; KMAX=4

def trees(leaves):
    leaves=tuple(leaves)
    if len(leaves)==1: yield leaves[0]; return
    first,rest=leaves[0],leaves[1:]
    for r in range(len(rest)+1):
        for sub in itertools.combinations(rest,r):
            A=(first,)+sub; B=tuple(x for x in rest if x not in sub)
            if not A or not B: continue
            for ta in trees(A):
                for tb in trees(B): yield (ta,tb)

def _walk(t,out):
    if isinstance(t,int): out.append(frozenset([t])); return frozenset([t])
    a=_walk(t[0],out); b=_walk(t[1],out); u=a|b; out.append(u); return u

def clades(t):
    out=[]; _walk(t,out); out.append(frozenset())
    return sorted(set(out),key=lambda x:(len(x),sorted(x)))

def tree_str(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({tree_str(t[0])},{tree_str(t[1])})"

def compositions(K, step=0.10, minw=0.10):
    n=int(round((1-K*minw)/step)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[minw+step*x for x in c]; last=1-sum(w)
        if last>=minw-1e-9: out.append(tuple(w+[round(last,6)]))
    return out

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    TOPO={K:[(tree_str(t),clades(t)) for t in trees(range(K))] for K in range(1,KMAX+1)}
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:(cbar[i],sig[i]) for i,g in enumerate(d.gene.values)}
        # 每个事件的基因（按 panel 顺序）
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if len(gs)<1: continue
            idx=[i for i,g in enumerate(d.gene.values) if g in gs]
            if not idx: continue
            ev.append(idx)
        if len(ev)<5: continue
        best={}
        for K in range(1,KMAX+1):
            wgrid=compositions(K)
            for tstr,cl in TOPO[K]:
                for w in wgrid:
                    tot=0.0
                    for idx in ev:
                        bst=-np.inf
                        for c in cl:
                            for dl in DELTAS:
                                cc=tuple(2+dl if k in c else 2 for k in range(K))
                                if not all(0<=x<=CMAX for x in cc): continue
                                mu=sum(w[k]*cc[k] for k in range(K))
                                ll=float(np.sum(-0.5*((cbar[idx]-mu)/sig[idx])**2
                                                -np.log(sig[idx])-0.5*np.log(2*np.pi)))
                                if ll>bst: bst=ll
                        tot+=bst
                    if K not in best or tot>best[K][0]: best[K]=(tot,tstr,w,cl)
        if not best: continue
        n=len(d); rec=dict(sample=s,rho=round(Rp,3),n=n)
        bics={}
        for K,val in best.items():
            ll,tstr,w,cl=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(n); bics[K]=bic
            rec[f"logL_K{K}"]=round(ll,1); rec[f"bic_K{K}"]=round(bic,1)
            rec[f"tree_K{K}"]=tstr; rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("=== 合并先验 + 基因级 BIC 选 K")
    print(T.K_bic.value_counts().sort_index().to_dict())
    cols=["sample","n","K_bic"]+[f"bic_K{k}" for k in range(1,KMAX+1)]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
