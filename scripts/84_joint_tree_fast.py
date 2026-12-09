#!/usr/bin/env python3
"""
广义模型（优化版）：每个树节点有自己的 delta

优化要点
  似然只依赖两个量：平均 CN 和 单倍型加权和 H1
  --> 预先枚举 (avg, H1) 的可达集合，去重后只算这些，而不是枚举全部状态组合

保留
  ✓ 合并先验表  ✓ 树约束  ✓ 深度+BAF 双似然  ✓ 交叉验证  ✓ 输出格式
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/joint_tree.csv"
SIG_FLOOR=0.08; MINCNT=2000; KMAX=3; KAPPA=60.0; WSTEP=0.20; WMIN=0.10
CMAX=8; CV=True; SEED=0; NREPEAT=3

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
def node_paths(t):
    nodes=[]; paths={}
    def walk(sub,path):
        idx=len(nodes); nodes.append(sub); np_=path+[idx]
        if isinstance(sub,int): paths[sub]=np_
        else: walk(sub[0],np_); walk(sub[1],np_)
    walk(t,[]); return nodes,paths
def ts(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({ts(t[0])},{ts(t[1])})"
def comps(K):
    n=int(round((1-K*WMIN)/WSTEP)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),K-1):
        w=[WMIN+WSTEP*x for x in c]; l=1-sum(w)
        if l>=WMIN-1e-9: out.append(tuple(round(x,4) for x in w+[l]))
    return out
def bb(a_,n_,p,kappa=KAPPA):
    p=np.clip(p,1e-6,1-1e-6); al=p*kappa; be=(1-p)*kappa
    return (gammaln(n_+1)-gammaln(a_+1)-gammaln(n_-a_+1)
            +gammaln(a_+al)-gammaln(al)+gammaln(n_-a_+be)-gammaln(be)
            -gammaln(n_+al+be)+gammaln(al+be))
def baf_ll(alt,n,p1,p2):
    if n.size==0: return 0.0
    l1=bb(alt,n,p1); l2=bb(alt,n,p2)
    return float(np.logaddexp(np.sum(l1),np.sum(l2))-np.log(2))

def build_pairs(K,tree,w,dgrid):
    """返回可达的 (avg, H1) 集合（去重）"""
    nodes,paths=node_paths(tree)
    nn=len(nodes)
    pairs=set()
    for dv in itertools.product(dgrid,repeat=nn):
        C=[2+sum(dv[i] for i in paths[k]) for k in range(K)]
        if any(c<0 or c>CMAX for c in C): continue
        avg=round(sum(w[k]*C[k] for k in range(K)),4)
        hs={0.0}
        for k in range(K):
            contrib={round(w[k]*h,4) for h in range(0,C[k]+1)}
            hs={round(a+b,4) for a in hs for b in contrib}
        for h in hs: pairs.add((avg,h))
    return sorted(pairs)

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    rng=np.random.default_rng(SEED)
    print("=== 预计算各 (K,树,w) 的可达 (平均CN, H1) 集合")
    PLAN={}
    for K in range(1,KMAX+1):
        dgrid=(-2,-1,0,1,2)          # 所有 K 用同一套，保证可比
        for t in trees(range(K)):
            nm=ts(t)
            for w in comps(K):
                pr=build_pairs(K,t,w,dgrid)
                PLAN[(K,nm,w)]=pr
        n=len(PLAN); print(f"  K={K} 完成, 累计 {n} 个 (树,w) 组合")
    print()
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        base=B[B["sample"]==s]
        if len(base)==0: continue
        acc_train={K:[] for K in range(1,KMAX+1)}
        acc_test ={K:[] for K in range(1,KMAX+1)}
        best_cfg={}
        nev=0
        for rep in range(NREPEAT):
            bs=base.copy(); bs["fold"]=rng.integers(0,2,len(bs))
            ev=[]
            for r in P.itertuples():
                gs=[x for x in str(r.genes).split(";") if x in gd]
                if not gs: continue
                idx=[gd[x] for x in gs]; sub=bs[bs.gene.isin(gs)]
                f0=sub[sub.fold==0]; f1=sub[sub.fold==1]
                ev.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                               a0=np.round(f0.tumor_baf.values*f0.depth.values).astype(int),
                               n0=f0.depth.values.astype(int),
                               a1=np.round(f1.tumor_baf.values*f1.depth.values).astype(int),
                               n1=f1.depth.values.astype(int)))
            if len(ev)<5: continue
            nev=len(ev)
            best={}
            for (K,nm,w),pairs in PLAN.items():
                P_avg=np.array([p[0] for p in pairs]); P_h=np.array([p[1] for p in pairs])
                tr=0.0; te=0.0
                for e in ev:
                    msk=np.abs(P_avg-e["cn"])<4*e["sig"]+1.0
                    if not msk.any(): msk=np.ones(len(pairs),bool)
                    av=P_avg[msk]; hh=P_h[msk]
                    D=2*(1-Rp)+Rp*av
                    p1=((1-Rp)+Rp*hh)/D
                    p2=((1-Rp)+Rp*(av-hh))/D
                    llcn=-0.5*((e["cn"]-av)/e["sig"])**2-np.log(e["sig"])
                    L=np.empty(len(av))
                    for i in range(len(av)):
                        L[i]=llcn[i]+baf_ll(e["a0"],e["n0"],p1[i],p2[i])
                    jl=int(np.argmax(L))
                    tr+=L[jl]
                    te+=baf_ll(e["a1"],e["n1"],p1[jl],p2[jl])
                if K not in best or tr>best[K][0]: best[K]=(tr,te,nm,w)
            for K,val in best.items():
                acc_train[K].append(val[0]); acc_test[K].append(val[1])
                best_cfg.setdefault(K,val)
        if not best_cfg: continue
        rec=dict(sample=s,rho=round(Rp,3),n_events=nev)
        for K in acc_test:
            if not acc_test[K]: continue
            rec[f"train_K{K}"]=round(float(np.mean(acc_train[K])),2)
            rec[f"test_K{K}"]=round(float(np.mean(acc_test[K])),2)
            nm,w=best_cfg[K][2],best_cfg[K][3]
            rec[f"tree_K{K}"]=nm; rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
        rec["K_test"]=max([K for K in acc_test if acc_test[K]],
                          key=lambda k:np.mean(acc_test[k]))
        rows.append(rec)
        print(f"  {s}  test->K{rec[chr(39)+chr(75)+chr(95)+chr(116)+chr(101)+chr(115)+chr(116)+chr(39)]}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print(f"\n=== 留出集选 K（{NREPEAT} 次重复平均）: {T.K_test.value_counts().sort_index().to_dict()}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
