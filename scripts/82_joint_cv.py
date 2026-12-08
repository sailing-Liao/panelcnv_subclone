#!/usr/bin/env python3
"""
联合模型的交叉验证：用一半 SNP 拟合，另一半验证

为什么需要
  联合模型比 CN-only 多了单倍型参数 a，K=3 更容易"赢"。
  只有留出数据也支持 K=3，才能说 K=3 是真的。

做法
  每个事件内的 SNP 随机分两半（fold 0/1）
  在 fold 0 上选最优 (K, 树, w, 每事件的 clade/δ/a)
  在 fold 1 上算该配置的 logL
  用**留出 logL** 选 K
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/joint_cv.csv"
SIG_FLOOR=0.08; MINCNT=2000; KMAX=3; KAPPA=60.0; WSTEP=0.20; WMIN=0.10
SEED=0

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
def comps(K):
    n=int(round((1-K*WMIN)/WSTEP)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[WMIN+WSTEP*x for x in c]; l=1-sum(w)
        if l>=WMIN-1e-9: out.append(tuple(round(x,4) for x in w+[l]))
    return out
def bb(a,n,p,kappa=KAPPA):
    p=np.clip(p,1e-6,1-1e-6); al=p*kappa; be=(1-p)*kappa
    return (gammaln(n+1)-gammaln(a+1)-gammaln(n-a+1)
            +gammaln(a+al)-gammaln(al)+gammaln(n-a+be)-gammaln(be)
            -gammaln(n+al+be)+gammaln(al+be))

def baf_ll(alt,n,f,Cc,Ca,a,Rp):
    """Cc = clade 的 CN（整数），Ca = 平均 CN（决定分母）"""
    if n.size==0: return 0.0
    D=2*(1-Rp)+Rp*Ca
    p1=((1-Rp)+Rp*((1-f)+f*a))/D
    p2=((1-Rp)+Rp*((1-f)+f*(Cc-a)))/D
    l1=bb(alt,n,p1); l2=bb(alt,n,p2)
    return float(np.logaddexp(np.sum(l1),np.sum(l2))-np.log(2))

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t")
    B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    rng=np.random.default_rng(SEED)
    TOPO={K:[(ts(t),clades(t)) for t in trees(range(K))] for K in range(1,KMAX+1)}
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bb_s=B[B["sample"]==s].copy()
        bb_s["fold"]=rng.integers(0,2,len(bb_s))
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            sub=bb_s[bb_s.gene.isin(gs)]
            ev.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                           a0=sub[sub.fold==0].alt.values.astype(int),
                           n0=sub[sub.fold==0].depth.values.astype(int),
                           a1=sub[sub.fold==1].alt.values.astype(int),
                           n1=sub[sub.fold==1].depth.values.astype(int)))
        if len(ev)<5: continue
        # 在 fold0 上选每事件最优状态，同时记录 fold1 的似然
        best={}
        for K in range(1,KMAX+1):
            for tname,cl in TOPO[K]:
                for w in comps(K):
                    tr=0.0; te=0.0
                    for e in ev:
                        b=-np.inf; arg=None
                        for c in cl:
                            f=float(sum(w[k] for k in c))
                            for dl in (-2,-1,1,2,3):
                                Cc=2+dl; Ca=2+f*dl
                                if Cc<0 or Ca<0.5 or Ca>12: continue
                                llcn=-0.5*((e["cn"]-Ca)/e["sig"])**2-np.log(e["sig"])
                                for a in range(0,Cc+1):
                                    v=llcn+baf_ll(e["a0"],e["n0"],f,Cc,Ca,a,Rp)
                                    if v>b: b=v; arg=(f,Cc,Ca,a)
                        tr+=b
                        if arg: te+=baf_ll(e["a1"],e["n1"],arg[0],arg[1],arg[2],arg[3],Rp)
                    if K not in best or tr>best[K][0]: best[K]=(tr,te,tname,w)
        if not best: continue
        rec=dict(sample=s,rho=round(Rp,3),n_events=len(ev))
        for K,val in best.items():
            rec[f"train_K{K}"]=round(val[0],2); rec[f"test_K{K}"]=round(val[1],2)
            rec[f"tree_K{K}"]=val[2]; rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in val[3])
        # 用留出似然选 K
        rec["K_test"]=max(best,key=lambda k:best[k][1])
        rec["K_train"]=max(best,key=lambda k:best[k][0])
        rows.append(rec)
        print(f"  {s}  train->K{rec['K_train']}  test->K{rec['K_test']}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("\n=== 用留出 SNP 选 K")
    print(T.K_test.value_counts().sort_index().to_dict())
    print(f"=== 用训练 SNP 选 K")
    print(T.K_train.value_counts().sort_index().to_dict())
    agree=(T.K_train==T.K_test).mean()
    print(f"\n训练与留出一致: {agree*100:.0f}%")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
