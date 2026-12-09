#!/usr/bin/env python3
"""
联合模型 v2：修正 BAF 似然、K 比较、候选范围

修的问题（来自审阅）
  P0-1  BAF 似然：旧版把整个事件的 SNP 似然加起来再混合两个峰
        -> 等于假设所有 SNP 的 ALT 在同一单倍型上（错）
        新版：每个 SNP 独立地 50/50 在 hap1/hap2，逐位点混合后再取 log 相加
  P0-2  K 比较：
        a) 候选范围统一：各 K 的终态 CN 都限制在 [0, CMAX]
        b) 双向留出：fold0 拟合 fold1 打分，且 fold1 拟合 fold0 打分，取平均
        c) 选定 K 后，用全量数据重拟合一次，树和 w 来自这次
  P1-1  同一 SNP 被两个重叠事件重复计分 -> 每个 SNP 只归给一个事件
        文档写明：现阶段只用先验的基因清单，cn/frac/weight 未进入评分

输出 data/panel27/joint_v2.csv
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/joint_v2.csv"
import os
RHO_SCALE=float(os.environ.get("RHO_SCALE","1.0"))
SIG_FLOOR=0.08; MINCNT=2000; KMAX=3; KAPPA=60.0
WSTEP=0.10; WMIN=0.10; CMAX=8; NREPEAT=2; SEED=0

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

def baf_ll_vec(alt,n,p1,p2):
    """
    每个 SNP 独立地 50/50 在 hap1/hap2 —— 逐位点混合
    alt,n: (ns,)  p1,p2: (np,)  ->  返回 (np,) 的对数似然
    """
    if n.size==0: return np.zeros(len(p1))
    A=alt[:,None]; N=n[:,None]
    l1=bb(A,N,p1[None,:]); l2=bb(A,N,p2[None,:])
    return np.sum(np.logaddexp(l1,l2)-np.log(2),axis=0)

def build_plan(K,tree,w):
    """枚举可达 (avg, H1)，终态 CN 限制在 [0,CMAX]（所有 K 一致）"""
    nodes,paths=node_paths(tree); nn=len(nodes)
    dlo, dhi = -2, CMAX-2          # 每个节点的 delta 范围；终态再检查 [0,CMAX]
    best={}                        # (avg,H1) -> 该拓扑上最少的非零 delta 数
    for dv in itertools.product(range(dlo,dhi+1),repeat=nn):
        C=[2+sum(dv[i] for i in paths[k]) for k in range(K)]
        if any(c<0 or c>CMAX for c in C): continue
        avg=round(sum(w[k]*C[k] for k in range(K)),4)
        nch=sum(1 for x in dv if x!=0)
        hs={0.0}
        for k in range(K):
            contrib={round(w[k]*h,4) for h in range(0,C[k]+1)}
            hs={round(a+b,4) for a in hs for b in contrib}
        for h in hs:
            key=(avg,h)
            if key not in best or nch<best[key]: best[key]=nch
    P=sorted(best)
    return (np.array([p[0] for p in P]), np.array([p[1] for p in P]),
            np.array([best[p] for p in P]))

LAM_TREE=float(os.environ.get("LAM_TREE","0.50"))
LAM_FRAC=float(os.environ.get("LAM_FRAC","0.50"))   # 携带比例弱先验的权重（0=不用）
SIG_FRAC=0.20                                        # scDNA frac 的不确定度（放宽）

def score(ev,Rp,PA,PH,NCH=None):
    """给定 (avg,H1) 候选，返回每个事件的 train/test 似然"""
    D=2*(1-Rp)+Rp*PA
    p1=((1-Rp)+Rp*PH)/D; p2=((1-Rp)+Rp*(PA-PH))/D
    tr=0.0; te=0.0
    for e in ev:
        msk=np.abs(PA-e["cn"])<4*e["sig"]+1.0
        if not msk.any(): msk=np.ones(len(PA),bool)
        # 方向约束：gain 只允许 avg>=2，loss 只允许 avg<=2
        if e.get("dir",0)==1:   msk &= (PA>=2-1e-9)
        elif e.get("dir",0)==-1: msk &= (PA<=2+1e-9)
        if not msk.any(): msk=np.ones(len(PA),bool)
        av=PA[msk]; hh=PH[msk]
        llcn=-0.5*((e["cn"]-av)/e["sig"])**2-np.log(e["sig"])
        L=llcn+baf_ll_vec(e["a0"],e["n0"],p1[msk],p2[msk])
        # 树简约先验：惩罚该候选在此拓扑上的改变次数
        if NCH is not None: L=L-LAM_TREE*NCH[msk]
        # scDNA 携带比例弱先验：|avg-2| 应接近 frac*delta（delta 为整数）
        if e.get("frac") is not None and LAM_FRAC>0:
            d=PA[msk]-2.0
            pen=np.min(np.stack([((d-e["frac"]*k)/SIG_FRAC)**2 for k in (-2,-1,1,2)],axis=0),axis=0)
            L=L-0.5*LAM_FRAC*pen
        j=int(np.argmax(L)); tr+=L[j]
        te+=baf_ll_vec(e["a1"],e["n1"],p1[msk][[j]],p2[msk][[j]])[0]
    return tr,te

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    # 每个 SNP 只归给一个事件（按基因第一次出现）
    gene2ev={}
    for i,r in enumerate(P.itertuples()):
        for g in str(r.genes).split(";"):
            if g and g not in gene2ev: gene2ev[g]=i
    print("=== 预计算候选集（各 K 的终态 CN 都限制在 [0,%d]）"%CMAX)
    PLAN={}
    for K in range(1,KMAX+1):
        for t in trees(range(K)):
            nm=ts(t)
            for w in comps(K):
                PLAN[(K,nm,w)]=build_plan(K,t,w)
    print(f"  {len(PLAN)} 个 (K,树,w) 组合")
    rng=np.random.default_rng(SEED)
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        Rp=float(np.clip(Rp*RHO_SCALE,0.05,0.95))
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s].copy()
        bs["evid"]=bs.gene.map(gene2ev)
        bs=bs.dropna(subset=["evid"]); bs["evid"]=bs.evid.astype(int)
        evs=[]
        for i,r in enumerate(P.itertuples()):
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            sub=bs[bs.evid==i]
            # 没有 SNP 也保留：BAF 项为空，深度项照用
            idx=[gd[x] for x in gs]
            _et=str(r.etype); _dir=1 if _et in ("amp","gain") else (-1 if _et in ("del","loss") else 0)
            _fr=float(r.frac) if np.isfinite(r.frac) else None
            evs.append(dict(i=i,cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                            sub=sub,dir=_dir,frac=_fr,etype=_et))
        if len(evs)<5: continue
        acc={}
        # 双向留出 × 重复
        for rep in range(NREPEAT):
            for direction in (0,1):
                ev=[]
                if direction==0:
                    # 只抽一次签，第二方向复用互补分折
                    folds={}
                    for e in evs:
                        folds[e["i"]]=rng.integers(0,2,len(e["sub"]))
                for e in evs:
                    sub=e["sub"].copy()
                    sub["fold"]=folds[e["i"]]
                    f0=sub[sub.fold==0]; f1=sub[sub.fold==1]
                    if direction==1: f0,f1=f1,f0
                    ev.append(dict(cn=e["cn"],sig=e["sig"],dir=e["dir"],frac=e["frac"],
                                   a0=np.round(f0.tumor_baf.values*f0.depth.values).astype(int),
                                   n0=f0.depth.values.astype(int),
                                   a1=np.round(f1.tumor_baf.values*f1.depth.values).astype(int),
                                   n1=f1.depth.values.astype(int)))
                best={}
                for (K,nm,w),(PA,PH,NC_) in PLAN.items():
                    tr,te=score(ev,Rp,PA,PH,NC_)
                    if K not in best or tr>best[K][0]: best[K]=(tr,te,nm,w)
                for K,val in best.items():
                    acc.setdefault(K,[]).append(val[1])
        # 全量重拟合（选定 K 后用它输出树和 w）
        full=[]
        for e in evs:
            sub=e["sub"]
            full.append(dict(cn=e["cn"],sig=e["sig"],dir=e["dir"],frac=e["frac"],
                             a0=np.round(sub.tumor_baf.values*sub.depth.values).astype(int),
                             n0=sub.depth.values.astype(int),
                             a1=np.array([],int),n1=np.array([],int)))
        fullbest={}
        for (K,nm,w),(PA,PH,NC_) in PLAN.items():
            tr,_=score(full,Rp,PA,PH,NC_)
            if K not in fullbest or tr>fullbest[K][0]: fullbest[K]=(tr,nm,w)
        rec=dict(sample=s,rho=round(Rp,3),n_events=len(evs))
        for K in acc:
            rec[f"test_K{K}"]=round(float(np.mean(acc[K])),2)
        for K in fullbest:
            rec[f"tree_K{K}"]=fullbest[K][1]; rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in fullbest[K][2])
        rows.append(rec)
        kt=max([K for K in acc],key=lambda k:np.mean(acc[k])) if acc else 0
        print(f"  {s}  test K={kt}",flush=True)
    T=pd.DataFrame(rows)
    if RHO_SCALE!=1.0:
        fn=OUT.replace(".csv",f"_rho{RHO_SCALE}.csv")
        T.to_csv(fn,index=False)
        print(f"\n写出 {fn}（rho 缩放 {RHO_SCALE}）")
    else:
        T.to_csv(OUT,index=False)
        print(f"\n写出 {OUT}")

if __name__=="__main__": main()
