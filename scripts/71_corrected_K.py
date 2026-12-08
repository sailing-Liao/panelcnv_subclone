#!/usr/bin/env python3
"""
修正基因级似然的「独立性假设」：用有效样本量

问题
----
70 里 logL = Σ_事件 Σ_基因 logN(...)，等于假设 520 个基因独立。
但同一事件内的基因共享同一个 δ 和 f，实际高度相关（ICC≈0.85）。
所以 n=520 严重高估了信息量。

修正
----
把每个事件当成**一个观测**：
    观测值 = 事件内基因 c̄ 的均值
    SE    = 事件内 SD / sqrt(n_eff),   n_eff = n/(1+(n-1)·ICC)
BIC 用 **事件数** 作为 n，而不是 520。

ICC 从数据估：τ²/(τ²+σ²)，τ² = 事件内方差 - 测量方差。

输出 data/panel27/corrected_gene_K.csv
"""
import itertools, numpy as np, pandas as pd

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; OUT="data/panel27/corrected_gene_K.csv"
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
        gd={g:i for i,g in enumerate(d.gene.values)}
        # 每个事件的均值、事件内方差、有效 n
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if len(gs)<1: continue
            idx=[gd[x] for x in gs]
            v=cbar[idx]; sg2=float(np.mean(sig[idx]**2))
            n=len(idx)
            wvar=float(np.var(v,ddof=1)) if n>1 else sg2
            tau2=max(wvar-sg2,0.0)                 # 事件内真实变异
            icc=tau2/(tau2+sg2) if (tau2+sg2)>0 else 0.0
            neff=n/(1+(n-1)*icc) if icc>0 else float(n)
            se=float(np.sqrt(sg2/neff)) if neff>0 else np.sqrt(sg2)
            # 事件内 SD 也算进来（保守）
            se=max(se,float(np.std(v,ddof=1)/np.sqrt(max(neff,1e-9))) if n>1 else se)
            ev.append(dict(idx=idx,mean=float(v.mean()),se=se,n=n,icc=icc,neff=neff))
        if len(ev)<5: continue
        best={}
        for K in range(1,KMAX+1):
            wgrid=compositions(K)
            for tstr,cl in TOPO[K]:
                for w in wgrid:
                    tot=0.0
                    for e in ev:
                        bst=-np.inf
                        for c in cl:
                            for dl in DELTAS:
                                cc=tuple(2+dl if k in c else 2 for k in range(K))
                                if not all(0<=x<=CMAX for x in cc): continue
                                mu=sum(w[k]*cc[k] for k in range(K))
                                ll=-0.5*((e["mean"]-mu)/e["se"])**2-np.log(e["se"])-0.5*np.log(2*np.pi)
                                if ll>bst: bst=ll
                        tot+=bst
                    if K not in best or tot>best[K][0]: best[K]=(tot,tstr,w)
        if not best: continue
        nev=len(ev)
        rec=dict(sample=s,rho=round(Rp,3),n_events=nev,
                 mean_icc=round(float(np.mean([e["icc"] for e in ev])),3),
                 mean_neff=round(float(np.mean([e["neff"] for e in ev])),2))
        bics={}
        for K,val in best.items():
            ll,tstr,w=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(nev); bics[K]=bic
            rec[f"bic_K{K}"]=round(bic,2); rec[f"tree_K{K}"]=tstr
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("=== 修正后（事件为观测单位，n=事件数）")
    print(T.K_bic.value_counts().sort_index().to_dict())
    print()
    print(f"平均 ICC: {T.mean_icc.median():.3f}   平均有效 n/事件: {T.mean_neff.median():.2f}")
    cols=["sample","n_events","mean_icc","mean_neff","K_bic"]+[f"bic_K{k}" for k in range(1,KMAX+1)]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
