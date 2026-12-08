#!/usr/bin/env python3
"""
完整的联合模型：同时用测序深度（CN）和 SNP 比例（BAF）

模型
----
对每个事件 e（合并先验的 47 个），假设：
  一部分克隆（clade c，权重和 f = Σ_{k∈c} w_k）获得 δ 个拷贝
  其余克隆保持 CN=2

  总 CN：      C̄_e = 2 + f·δ
  单倍型：     clade 内 (h1,h2) = (a, 2+δ−a)，clade 外 (1,1)

  深度观测：   c̄_e ~ N( C̄_e , σ_CN )
  杂合 SNP：   B 等位在 hap1 或 hap2（各 1/2）
               p_1 = [(1−ρ) + ρ((1−f)·1 + f·a)] / D
               p_2 = [(1−ρ) + ρ((1−f)·1 + f·(2+δ−a))] / D
               D   = 2(1−ρ) + ρ·C̄_e
               BAF ~ ½ BetaBin(p_1) + ½ BetaBin(p_2)

对每个 (K, 树, w)：逐事件选最优 (clade, δ, a)，两个似然相乘，BIC 选 K。

输出 data/panel27/joint_model.csv, joint_model_detail.csv
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln, logsumexp

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
GB="data/baf_panelcnv/gene_baf.tsv"
OUT="data/panel27/joint_model.csv"; OUTD="data/panel27/joint_model_detail.csv"
SIG_FLOOR=0.08; MINCNT=2000; KMAX=4; KAPPA=60.0

def trees(l):
    l=tuple(l)
    if len(l)==1: yield l[0]; return
    f,r=l[0],l[1:]
    for k in range(len(r)+1):
        for s in itertools.combinations(r,k):
            A=(f,)+s; B=tuple(x for x in r if x not in s)
            if not A or not B: continue
            for a in trees(A):
                for b in trees(B): yield (a,b)
def _w(t,o):
    if isinstance(t,int): o.append(frozenset([t])); return frozenset([t])
    a=_w(t[0],o); b=_w(t[1],o); u=a|b; o.append(u); return u
def clades(t):
    o=[]; _w(t,o); o.append(frozenset()); return sorted(set(o),key=lambda x:(len(x),sorted(x)))
def ts(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({ts(t[0])},{ts(t[1])})"
def comps(K,step=0.10,mw=0.10):
    n=int(round((1-K*mw)/step)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[mw+step*x for x in c]; l=1-sum(w)
        if l>=mw-1e-9: out.append(tuple(w+[round(l,6)]))
    return out

def betabin_ll(a,n,p,kappa=KAPPA):
    """Beta-Binomial log 似然（p 越小越集中，kappa 控制过度离散）"""
    p=np.clip(p,1e-6,1-1e-6)
    al=p*kappa; be=(1-p)*kappa
    return (gammaln(n+1)-gammaln(a+1)-gammaln(n-a+1)
            +gammaln(a+al)-gammaln(al)+gammaln(n-a+be)-gammaln(be)
            -gammaln(n+al+be)+gammaln(al+be))

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t")
    B["alt"]=np.round(B.tumor_baf*B.depth).astype(int)
    B["alt"]=B.alt.clip(0)
    B["ref"]=(B.depth-B.alt).clip(0)
    TOPO={K:[(ts(t),clades(t)) for t in trees(range(K))] for K in range(1,KMAX+1)}
    rows=[]; det=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bb=B[B["sample"]==s]
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            snp=bb[bb.gene.isin(gs)]
            ev.append(dict(idx=idx,cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                           alt=snp.alt.values.astype(int),n=snp.depth.values.astype(int)))
        if len(ev)<5: continue
        best={}
        for K in range(1,KMAX+1):
            for tname,cl in TOPO[K]:
                for w in comps(K):
                    tot=0.0
                    for e in ev:
                        bst=-np.inf
                        for c in cl:
                            f=float(sum(w[k] for k in c))
                            for dl in range(-2,5):
                                Cc=2+dl                 # clade 的 CN（整数）
                                Ca=2+f*dl               # 平均 CN
                                if Cc<0 or Ca<0.5 or Ca>12: continue
                                ll_cn=-0.5*((e["cn"]-Ca)/e["sig"])**2-np.log(e["sig"])
                                D=2*(1-Rp)+Rp*Ca
                                for a in range(0,Cc+1):
                                    b=Cc-a
                                    p1=((1-Rp)+Rp*((1-f)*1+f*a))/D
                                    p2=((1-Rp)+Rp*((1-f)*1+f*b))/D
                                    if e["n"].size:
                                        l1=betabin_ll(e["alt"],e["n"],p1)
                                        l2=betabin_ll(e["alt"],e["n"],p2)
                                        ll_baf=float(np.sum(np.log(0.5*np.exp(l1)+0.5*np.exp(l2))))
                                    else: ll_baf=0.0
                                    v=ll_cn+ll_baf
                                    if v>bst: bst=v
                        tot+=bst
                    if K not in best or tot>best[K][0]: best[K]=(tot,tname,w)
        if not best: continue
        nev=len(ev)
        rec=dict(sample=s,rho=round(Rp,3),n_events=nev)
        bics={}
        for K,val in best.items():
            ll,tname,w=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(nev); bics[K]=bic
            rec[f"bic_K{K}"]=round(bic,2); rec[f"tree_K{K}"]=tname
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
        print(f"  {s} K={rec['K_bic']}  " + " ".join(f"K{k}:{bics[k]:.0f}" for k in sorted(bics)))
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("\n=== 联合模型选 K")
    print(T.K_bic.value_counts().sort_index().to_dict())
    print(f"写出 {OUT}")

if __name__=="__main__": main()
