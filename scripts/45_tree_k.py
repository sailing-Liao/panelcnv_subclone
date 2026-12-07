#!/usr/bin/env python3
"""
用「树」约束 K：K=2/3/4，每样本选最优 (K, 拓扑, w)

为什么能升到 K>2
----------------
在克隆树里，一个事件发生在某个节点上，就出现在该节点的**所有后代**中。
所以"携带该事件的克隆集合"一定是树的某个 **clade**（后代叶集合）。

树共有 2K-1 个节点 -> 最多 2K-1 个合法子集（K 个叶 + K-1 个内部节点），
**而不是全部的 2^K-1**。这把搜索空间从指数压到线性。

K=2: 1 种拓扑；K=3: 3 种；K=4: 15 种。

对每种拓扑，合法子集 = 它的 clade 集合；事件只能落到 clade 上。
"""
import itertools
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; STATES="data/panel27/baf_states.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/panel27/tree_k.csv"; OUT_M="data/panel27/tree_k_matrix.csv"

def trees(leaves):
    """生成所有有根二叉树（每个只出一次：一侧始终包含第一个叶）"""
    leaves=tuple(leaves)
    if len(leaves)==1:
        yield leaves[0]; return
    first, rest = leaves[0], leaves[1:]
    for r in range(len(rest)+1):
        for sub in itertools.combinations(rest, r):
            A=(first,)+sub
            B=tuple(x for x in rest if x not in sub)
            if len(A)==0 or len(B)==0: continue
            for ta in trees(A):
                for tb in trees(B):
                    yield (ta,tb)

def _walk(t, out):
    if isinstance(t,int):
        out.append(frozenset([t])); return frozenset([t])
    a=_walk(t[0],out); b=_walk(t[1],out)
    u=a|b; out.append(u); return u

def clades(t):
    """返回所有节点的后代叶集合列表（叶=单元素集，内部节点=并集）"""
    out=[]; _walk(t,out)
    out.append(frozenset())      # 空集 = 该事件不存在（f=0）
    return out

def tree_str(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({tree_str(t[0])},{tree_str(t[1])})"

def main():
    C=pd.read_csv(CCF).drop_duplicates(["sample","event"])
    S=pd.read_csv(STATES)[["sample","event","state","cn"]]
    D=C.merge(S,on=["sample","event"],how="left")
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    dt={r["event_id"]:r["event_type"] for r in pd.read_csv(PRIOR).to_dict("records")}
    def dl(st,cn,e):
        if st=="CNLOH": return 0.0
        if np.isfinite(cn) and cn!=2: return float(cn)-2.0
        return 1.0 if dt.get(e) in ("gain","amp") else -1.0

    # 预生成拓扑
    TOPO={}
    for K in (2,3,4):
        ts=list(trees(range(K)))
        TOPO[K]=[(tree_str(t), clades(t)) for t in ts]

    rows=[]; mats=[]
    for s,d in D.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        d=d.copy(); d["delta"]=[dl(a,b,e) for a,b,e in zip(d.state,d.cn,d.event)]
        d=d[d.delta!=0]
        if len(d)<6: continue
        g=(2**d.dev.values-1)/d.delta.values
        evs=d.event.values; n=len(g)
        sst=float(np.mean((g-g.mean())**2))
        for K in (2,3,4):
            step=0.05 if K<=3 else 0.10
            grid=np.arange(0.05,0.96,step)
            if K==2:
                wcands=[(x,) for x in grid if 1-x>=0.05]
            elif K==3:
                wcands=[(a,b) for a in grid for b in grid if 1-a-b>=0.05]
            else:
                wcands=[(a,b,c) for a in grid for b in grid for c in grid if 1-a-b-c>=0.05]
            best=(np.inf,None)
            for tname,cl in TOPO[K]:
                cl=sorted(set(cl), key=lambda x:(len(x),sorted(x)))
                for w0 in wcands:
                    w=tuple(w0)+(1.0-sum(w0),)      # 补上最后一个权重
                    vals=np.array([sum(w[k] for k in c) for c in cl])
                    lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
                    resid=float(np.mean((g-vals[lab])**2))
                    if resid<best[0]: best=(resid,(tname,cl,w,lab,vals))
            if best[1] is None: continue
            resid,(tname,cl,w,lab,vals)=best
            # 该拓扑下用到几个内部节点（= 几个共享事件组）
            used=len(set(lab))
            rows.append(dict(sample=s,K=K,tree=tname,
                             w="/".join(f"{x:.2f}" for x in w),
                             rmse=round(np.sqrt(resid),4),
                             R2=round(1-resid/sst,3) if sst>1e-12 else np.nan,
                             n_clades=len(cl), used=used,
                             tiny=int(sum(1 for x in w if x<0.10))))
            for i,j in enumerate(lab):
                mats.append(dict(sample=s,K=K,tree=tname,event=evs[i],
                                 g=round(float(g[i]),3),
                                 clade="+".join(str(k+1) for k in sorted(cl[j])),
                                 f=round(float(vals[j]),3)))
    T=pd.DataFrame(rows); M=pd.DataFrame(mats)
    T.to_csv(OUT,index=False); M.to_csv(OUT_M,index=False)
    print("=== 每样本在不同 K 下的最优树")
    print(T.to_string(index=False))
    print("\n=== 各 K 汇总")
    for K in (2,3,4):
        x=T[T.K==K]
        if not len(x): continue
        print(f"  K={K}: R² 中位 {x.R2.median():.3f}  rmse 中位 {x.rmse.median():.4f}  "
              f"有tiny的 {int((x.tiny>0).sum())}/{len(x)}")
    print(f"\n写出 {OUT}")

if __name__=="__main__": main()
