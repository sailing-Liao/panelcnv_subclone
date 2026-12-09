#!/usr/bin/env python3
"""
广义联合模型：每个【树节点】有自己的拷贝数改变

与老模型的关系
  老模型:  某个 clade 的 CN = 2+delta, 其余必须 = 2
  广义模型: C_k = 2 + Σ_{node ∈ path(k)} delta_node
            老模型是"只有 clade 节点非零"的特例

保留的东西
  ✓ 合并先验表（文献+scDNA）
  ✓ 树约束（事件沿谱系继承）
  ✓ 深度似然 + BAF 似然
  ✓ 交叉验证（切 SNP、冻结状态）
  ✓ 输出格式兼容 50_pipeline / 46

输出 data/panel27/joint_tree.csv
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/joint_tree.csv"
SIG_FLOOR=0.08; MINCNT=2000; KMAX=3; KAPPA=60.0; WSTEP=0.20; WMIN=0.10
DELTA_GRID=(-2,-1,0,1,2); CMAX=8; CV=True; SEED=0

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
    """返回 nodes 列表 与 每个叶到根的节点索引路径"""
    nodes=[]; paths={}
    def walk(sub,path):
        idx=len(nodes); nodes.append(sub)
        np_=path+[idx]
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

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t")
    B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    rng=np.random.default_rng(SEED)
    TOPO={}
    for K in range(1,KMAX+1):
        lst=[]
        for t in trees(range(K)):
            nodes,paths=node_paths(t)
            lst.append((ts(t),nodes,paths,len(nodes)))
        TOPO[K]=lst
    print("=== 树与节点数")
    for K in TOPO: print(f"  K={K}: {len(TOPO[K])} 种树, 节点数 {TOPO[K][0][3]}")
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s].copy()
        if CV: bs["fold"]=rng.integers(0,2,len(bs))
        ev=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            sub=bs[bs.gene.isin(gs)]
            ev.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                           a0=sub[sub.fold==0].alt.values.astype(int),
                           n0=sub[sub.fold==0].depth.values.astype(int),
                           a1=sub[sub.fold==1].alt.values.astype(int),
                           n1=sub[sub.fold==1].depth.values.astype(int)))
        if len(ev)<5: continue
        best={}
        for K in range(1,KMAX+1):
            for tname,nodes,paths,nn in TOPO[K]:
                for w in comps(K):
                    tr=0.0; te=0.0
                    for e in ev:
                        bst=-np.inf; arg=None
                        # 枚举每个节点的 delta，剪枝：平均 CN 必须接近观测
                        for dvec in itertools.product(DELTA_GRID,repeat=nn):
                            C=[2+sum(dvec[i] for i in paths[k]) for k in range(K)]
                            if any(c<0 or c>CMAX for c in C): continue
                            avg=sum(w[k]*C[k] for k in range(K))
                            if abs(avg-e["cn"])>4*e["sig"]+1.0: continue
                            llcn=-0.5*((e["cn"]-avg)/e["sig"])**2-np.log(e["sig"])
                            D=2*(1-Rp)+Rp*avg
                            # 单倍型：每个克隆的 h1 从 0..C[k]
                            for h1 in itertools.product(*[range(0,c+1) for c in C]):
                                H1=sum(w[k]*h1[k] for k in range(K))
                                H2=avg-H1
                                p1=((1-Rp)+Rp*H1)/D
                                p2=((1-Rp)+Rp*H2)/D
                                v=llcn+baf_ll(e["a0"],e["n0"],p1,p2)
                                if v>bst: bst=v; arg=(avg,H1,D)
                        tr+=bst
                        if arg:
                            p1=((1-Rp)+Rp*arg[1])/arg[2]
                            p2=((1-Rp)+Rp*(arg[0]-arg[1]))/arg[2]
                            te+=baf_ll(e["a1"],e["n1"],p1,p2)
                    if K not in best or tr>best[K][0]: best[K]=(tr,te,tname,w)
        if not best: continue
        nev=len(ev); rec=dict(sample=s,rho=round(Rp,3),n_events=nev)
        bics={}
        for K,val in best.items():
            ll,tname,w=val
            p=(K-1)+np.log2(max(len(TOPO[K]),1))
            bics[K]=-2*ll+p*np.log(nev)
            rec[f"train_K{K}"]=round(val[0],2); rec[f"test_K{K}"]=round(val[1],2)
            rec[f"tree_K{K}"]=tname; rec[f"w_K{K}"]="/".join(f"{x:.2f}" for x in w)
            rec[f"bic_K{K}"]=round(bics[K],2)
        rec["K_train"]=min(bics,key=bics.get)
        rec["K_test"]=max(best,key=lambda k:best[k][1])
        rec["K_bic"]=rec["K_train"]
        rows.append(rec)
        print(f"  {s}  train->K{rec['K_train']}  test->K{rec['K_test']}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print(f"\n=== 训练集(BIC)选 K: {T.K_train.value_counts().sort_index().to_dict()}")
    print(f"=== 留出集选 K:      {T.K_test.value_counts().sort_index().to_dict()}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
