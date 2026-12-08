#!/usr/bin/env python3
"""
同时用「测序深度（CN）」和「SNP 比例（LOH）」选 K

为什么这比单用 CN 强
--------------------
CN 与 LOH 几乎不相关（实测 r=0.04）——它们是**两个独立的测量**：
  CN  : 拷贝数变了多少（深度）
  LOH : 等位比例是否失衡（SNP 比例），可以拷贝数正常也 LOH
所以每个基因有 2 个观测，而不是 1 个。

模型
  每个基因 g:
    观测1  c̄_g            -> N( Σ_k w_k C_k , σ_CN )
    观测2  loh_frac_g     -> Beta 近似, 期望 = Σ_{k∈LOH} w_k
  LOH 的期望：若克隆子集 L 发生 LOH，则 loh_frac ≈ Σ_{k∈L} w_k

  对每个事件，状态 = (clade, δ_CN, LOH标志)；两个观测相乘。

输入
  data/baf_panelcnv/gene_baf.tsv        (pair_id gene n_het loh_frac loh_call)
  data/prior/combined_prior.csv         事件表
  data/panel27/r_matrix_fixed.tsv       CN
输出
  data/panel27/joint_CN_BAF_K.csv
"""
import itertools, numpy as np, pandas as pd

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; GB="data/baf_panelcnv/gene_baf.tsv"
OUT="data/panel27/joint_CN_BAF_K.csv"
CMAX=5; SIG_FLOOR=0.08; MINCNT=2000; DELTAS=[-2,-1,1,2]; KMAX=4
LOH_SIG=0.20          # loh_frac 的观测噪声（保守）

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
def cl(t):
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

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    GBd=pd.read_csv(GB,sep="\t").rename(columns={"pair_id":"sample"})
    loh=GBd.dropna(subset=["loh_frac"]).set_index(["sample","gene"]).loh_frac.to_dict()
    nhet=GBd.set_index(["sample","gene"]).n_het.to_dict()
    TOPO={K:[(ts(t),cl(t)) for t in trees(range(K))] for K in range(1,KMAX+1)}
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            lv=[loh[(s,x)] for x in gs if (s,x) in loh]
            ev.append(dict(idx=idx,cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                           loh=float(np.mean(lv)) if lv else np.nan,
                           n_loh=len(lv)))
        if len(ev)<5: continue
        best={}
        for K in range(1,KMAX+1):
            for t,c in TOPO[K]:
                for w in comps(K):
                    tot=0.0
                    for e in ev:
                        b=-np.inf
                        for cc in c:
                            for dl in DELTAS:
                                cnk=tuple(2+dl if k in cc else 2 for k in range(K))
                                if not all(0<=x<=CMAX for x in cnk): continue
                                mu=sum(w[k]*cnk[k] for k in range(K))
                                ll=-0.5*((e["cn"]-mu)/e["sig"])**2-np.log(e["sig"])
                                # LOH 项：只有该事件有 BAF 数据时才加
                                if np.isfinite(e["loh"]):
                                    f_loh=float(sum(w[k] for k in cc))   # 该 clade 的 LOH 比例
                                    ll+=-0.5*((e["loh"]-f_loh)/LOH_SIG)**2
                                if ll>b: b=ll
                        tot+=b
                    if K not in best or tot>best[K][0]: best[K]=(tot,t,w)
        if not best: continue
        nev=len(ev); rec=dict(sample=s,rho=round(Rp,3),n_events=nev,
                              n_with_loh=sum(1 for e in ev if np.isfinite(e["loh"])))
        bics={}
        for K,val in best.items():
            ll,t,w=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bic=-2*ll+p*np.log(nev); bics[K]=bic
            rec[f"bic_K{K}"]=round(bic,2); rec[f"tree_K{K}"]=t
            rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_bic"]=min(bics,key=bics.get)
        rows.append(rec)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("=== 联合 CN + BAF(LOH) 选 K")
    print(T.K_bic.value_counts().sort_index().to_dict())
    print(f"平均每样本有 LOH 数据的事件数: {T.n_with_loh.mean():.1f} / {T.n_events.mean():.1f}")
    cols=["sample","n_events","n_with_loh","K_bic"]+[f"bic_K{k}" for k in range(1,KMAX+1)]
    print(T[cols].sort_values("sample").to_string(index=False))
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
