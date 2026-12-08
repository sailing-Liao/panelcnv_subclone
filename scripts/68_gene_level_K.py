#!/usr/bin/env python3
"""
在**基因级**（520 个基因）选 K —— 事件级只有 10 个数，识别不了 K

对每个 K 和每种树拓扑：
  1. 树的 clade 给出合法子集（含空集）
  2. 状态 = (clade, δ)，δ∈{-2,-1,1,2}
  3. 基因级 HMM，前向算法算边缘似然
  4. BIC = -2logL + p·log(n)，p = (K-1) + log2(拓扑数)
选 BIC 最小的 K。

输出: data/panel27/gene_level_K.csv
"""
import itertools, numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
OUT="data/panel27/gene_level_K.csv"
CMAX=4; L=100e6; SIG_FLOOR=0.08; P_FLOOR=0.03; MINCNT=2000
DELTAS=[-2,-1,1,2]; KMAX=4

def compositions(K, step=0.10, minw=0.10):
    n=int(round((1-K*minw)/step)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[minw+step*x for x in c]; last=1-sum(w)
        if last>=minw-1e-9: out.append(tuple(w+[round(last,6)]))
    return out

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

def hmm_logL(cbar, sig, chrnum, start, states, w):
    K=len(w)
    mu=np.array([sum(w[k]*st[0][k] for k in range(K)) for st in states])
    S=len(states)
    E=np.exp(-0.5*((cbar[:,None]-mu[None,:])/sig[:,None])**2); E=np.clip(E,1e-300,None)
    gap=np.full(len(cbar),np.inf)
    gap[1:]=np.where(chrnum[1:]==chrnum[:-1],
                     np.maximum(start[1:]-start[:-1],1.0),np.inf)
    logA=np.full(S,-np.inf); logA=E[0]/max(E[0].sum(),1e-300); logA=np.log(np.clip(logA,1e-300,None))
    for t in range(1,len(cbar)):
        e=min(max(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0),0.999)
        Tm=(1-e)*np.eye(S)+e*np.full((S,S),1.0/S)
        # forward in log space（用归一化避免下溢）
        m=logA.max(); a=np.exp(logA-m)
        v=(a@Tm)*E[t]; s=v.sum()
        if s<=0: return -np.inf
        logA=np.log(v/s)+m+np.log(s)
    m=logA.max(); return float(m+np.log(np.exp(logA-m).sum()))

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    TOPO={}
    for K in range(1,KMAX+1):
        ts=list(trees(range(K)))
        TOPO[K]=[(tree_str(t),clades(t)) for t in ts]
    print("每 K 的拓扑数与最大状态数:")
    for K in TOPO:
        cl=TOPO[K][0][1]
        ns=len(cl)*len(DELTAS)
        print(f"  K={K}: {len(TOPO[K])} 种拓扑, {len(cl)} 个 clade -> 最多 {ns} 个状态")
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        dev=d.r.values-np.median(d.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        best={}
        for K in range(1,KMAX+1):
            wgrid=compositions(K)
            for tstr,cl in TOPO[K]:
                states=[]
                for c in cl:
                    if len(c)==0: states.append((tuple(2 for _ in range(K)),)); continue
                    for dl in DELTAS:
                        cc=tuple(2+dl if k in c else 2 for k in range(K))
                        if all(0<=x<=CMAX for x in cc): states.append((cc,))
                if not states: continue
                for w in wgrid:
                    ll=hmm_logL(cbar,sig,d.chrnum.values,d.start.values,states,w)
                    if K not in best or ll>best[K][0]: best[K]=(ll,tstr,w)
        if not best: continue
        n=len(d); rec=dict(sample=s,rho=round(Rp,3),n=n)
        bics={}
        for K,val in best.items():
            ll,tstr,wsel=val[0],val[1],val[2]
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(n)
            bics[K]=bic
            rec[f"logL_K{K}"]=round(ll,1); rec[f"bic_K{K}"]=round(bic,1)
            rec[f"tree_K{K}"]=tstr
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in wsel)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("\n=== 基因级 BIC 选 K")
    print(T.K_bic.value_counts().sort_index().to_dict())
    cols=["sample","n","K_bic"]+[f"bic_K{k}" for k in range(1,KMAX+1) if f"bic_K{k}" in T]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
