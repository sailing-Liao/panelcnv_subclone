#!/usr/bin/env python3
"""
用「事件内有效样本量」重新选 K

修正依据（实测，跨 26 样本）
  全部 481 基因: 平均 r=0.003, n_eff=213（压缩 2.3 倍）
  事件内: 平均 r=0.03-0.35, 每事件 n_eff≈4.95
  25 个事件合计 n_eff≈124（不是 520，也不是 46）

模型
  每个事件一个观测 = 事件内 c̄ 的均值
  SE = 事件内 SD / sqrt(n_eff)
  BIC 的 n = Σ n_eff

输出 data/panel27/K_within_event.csv
"""
import itertools, numpy as np, pandas as pd

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; OUT="data/panel27/K_within_event.csv"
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
def _w(t,o):
    if isinstance(t,int): o.append(frozenset([t])); return frozenset([t])
    a=_w(t[0],o); b=_w(t[1],o); u=a|b; o.append(u); return u
def clades(t):
    o=[]; _w(t,o); o.append(frozenset()); return sorted(set(o),key=lambda x:(len(x),sorted(x)))
def tstr(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({tstr(t[0])},{tstr(t[1])})"
def comps(K,step=0.10,mw=0.10):
    n=int(round((1-K*mw)/step)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[mw+step*x for x in c]; l=1-sum(w)
        if l>=mw-1e-9: out.append(tuple(w+[round(l,6)]))
    return out

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    # ---- 跨样本相关矩阵（用于 n_eff）
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cb=2.0+(2**dev-1)*2.0/Rp
        for g,v in zip(d.gene.values,cb): rows.append((g,v,s))
    D=pd.DataFrame(rows,columns=["gene","cbar","sample"])
    M=D.pivot_table(index="gene",columns="sample",values="cbar")
    X=M.values-np.nanmean(M.values,axis=1,keepdims=True)
    X=np.nan_to_num(X)
    nrm=np.linalg.norm(X,axis=1,keepdims=True)
    C=np.clip((X/np.maximum(nrm,1e-9))@(X/np.maximum(nrm,1e-9)).T,-1,1)
    C=np.nan_to_num(C,nan=0.0); np.fill_diagonal(C,1.0)
    genes=M.index.tolist(); g2i={g:i for i,g in enumerate(genes)}
    print(f"相关矩阵: {len(genes)} 基因, 全基因 n_eff={len(genes)**2/C.sum():.0f}")
    TOPO={K:[(tstr(t),clades(t)) for t in trees(range(K))] for K in range(1,KMAX+1)}
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if len(gs)<1: continue
            idx=[gd[x] for x in gs]; v=cbar[idx]; m=len(idx)
            gg=[g2i[x] for x in gs if x in g2i]
            if len(gg)>=2:
                sub=C[np.ix_(gg,gg)]; neff=m**2/sub.sum()
            else: neff=1.0
            sd=float(np.std(v,ddof=1)) if m>1 else float(np.mean([0.2]))
            se=sd/np.sqrt(max(neff,1e-9))
            ev.append(dict(mean=float(v.mean()),se=max(se,1e-3),neff=neff,n=m))
        if len(ev)<5: continue
        NEFF=float(sum(e["neff"] for e in ev))
        best={}
        for K in range(1,KMAX+1):
            for t,cl in TOPO[K]:
                for w in comps(K):
                    tot=0.0
                    for e in ev:
                        b=-np.inf
                        for c in cl:
                            for dl in DELTAS:
                                cc=tuple(2+dl if k in c else 2 for k in range(K))
                                if not all(0<=x<=CMAX for x in cc): continue
                                mu=sum(w[k]*cc[k] for k in range(K))
                                ll=-0.5*((e["mean"]-mu)/e["se"])**2-np.log(e["se"])-0.5*np.log(2*np.pi)
                                if ll>b: b=ll
                        tot+=b
                    if K not in best or tot>best[K][0]: best[K]=(tot,t,w)
        if not best: continue
        rec=dict(sample=s,rho=round(Rp,3),n_events=len(ev),neff_total=round(NEFF,1))
        bics={}
        for K,val in best.items():
            ll,t,w=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(NEFF); bics[K]=bic
            rec[f"bic_K{K}"]=round(bic,2); rec[f"tree_K{K}"]=t
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("=== 用事件内有效样本量的 BIC")
    print(T.K_bic.value_counts().sort_index().to_dict())
    print(f"平均 n_eff 合计: {T.neff_total.median():.0f}")
    cols=["sample","n_events","neff_total","K_bic"]+[f"bic_K{k}" for k in range(1,KMAX+1)]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
