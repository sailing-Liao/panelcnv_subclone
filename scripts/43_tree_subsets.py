#!/usr/bin/env python3
"""
建树：用「子集和」模型同时给出克隆比例与系统树

核心
----
若某事件被克隆子集 S ⊆ {1..K} 携带，则该事件的携带比例是
    f_e = Σ_{k∈S} w_k
所以全部可能的水平就是 **所有非空子集和**（加 0 表示不存在）：
    K=2 -> {0, w1, w2, 1}
    K=3 -> {0, w1, w2, w3, w1+w2, w1+w3, w2+w3, 1}   ← 注意有 7 个非空子集

每个克隆的基因型 = { e : k ∈ S_e }。若 events(A) ⊂ events(B)，则 A 是 B 的祖先。
据此直接读出树：线性 A→B→C，或分支 A→B / A→C。

对 w 做网格搜索（K=2:1维, K=3:2维, K=4:3维），每个 w 下把事件分到最近的子集和。
"""
import itertools
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; STATES="data/panel27/baf_states.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
OUT="data/panel27/tree_fit.csv"; OUT_M="data/panel27/tree_matrix.csv"

def subset_sums(w):
    """返回 [(S, 值和)]，S 是克隆下标的 tuple"""
    K=len(w); out=[((),0.0)]
    for r in range(1,K+1):
        for S in itertools.combinations(range(K),r):
            out.append((S,float(sum(w[k] for k in S))))
    return out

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
    rows=[]; mats=[]
    for s,d in D.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        d=d.copy(); d["delta"]=[dl(a,b,c) for a,b,c in zip(d.state,d.cn,d.event)]
        d=d[d.delta!=0]
        if len(d)<5: continue
        g=(2**d.dev.values-1)/d.delta.values
        evs=d.event.values
        for K in (2,3,4):
            step=0.05 if K==2 else (0.05 if K==3 else 0.1)
            best=(np.inf,None)
            grid=np.arange(0.05,0.96,step)
            if K==2:
                cands=[(x,1-x) for x in grid]
            elif K==3:
                cands=[(a,b,1-a-b) for a in grid for b in grid if 1-a-b>=0.05]
            else:
                cands=[(a,b,c,1-a-b-c) for a in np.arange(0.05,0.91,0.10)
                       for b in np.arange(0.05,0.91,0.10) for c in np.arange(0.05,0.91,0.10)
                       if 1-a-b-c>=0.05]
            for w in cands:
                ss=subset_sums(w)
                vals=np.array([v for _,v in ss])
                lab=np.argmin(np.abs(g[:,None]-vals[None,:]),axis=1)
                pred=vals[lab]
                resid=float(np.mean((g-pred)**2))
                if resid<best[0]: best=(resid,(np.array(w),ss,lab,pred))
            if best[1] is None: continue
            resid,(w,ss,lab,pred)=best
            kappa=float(np.percentile(g,95))       # 树干尺度（近似）
            # 树：每个克隆的事件集
            sets=[set() for _ in range(K)]
            for i,j in enumerate(lab):
                for k in ss[j][0]: sets[k].add(evs[i])
            # 祖先关系：events(a) 是 events(b) 的真子集（空集也算 —— 没有私有事件的克隆是祖先）
            anc=[f"{a+1}->{b+1}" for a in range(K) for b in range(K)
                 if a!=b and sets[a]<sets[b]]
            # 拓扑：按事件数排序后看是否成链
            order=sorted(range(K), key=lambda k: len(sets[k]))
            chain=all(sets[order[i]] <= sets[order[i+1]] for i in range(K-1))
            same=len({frozenset(x) for x in sets})==1
            if same: topo="全部相同"
            elif chain and len(anc)>0: topo="线性(链)"
            elif anc: topo="分支(有祖先关系)"
            else: topo="平行(各自有私有事件)"
            sst=float(np.mean((g-g.mean())**2))
            rows.append(dict(sample=s,K=K,rho=round(Rp,3),
                             w="/".join(f"{x:.2f}" for x in w),
                             rmse=round(np.sqrt(resid),4),
                             R2=round(1-resid/sst,3) if sst>1e-12 else np.nan,
                             n_subsets_used=len(set(lab)),
                             private=[len(sets[k]) for k in range(K)],
                             ancestor=";".join(sorted(set(anc))) if anc else "无嵌套",
                             topology=topo,
                             tiny_clone=int(sum(1 for x in w if x<0.10))))
            for i,j in enumerate(lab):
                mats.append(dict(sample=s,K=K,event=evs[i],g=round(float(g[i]),3),
                                 subset="+".join(str(k+1) for k in ss[j][0]) or "不存在",
                                 f=round(float(ss[j][1]),3)))
    T=pd.DataFrame(rows); M=pd.DataFrame(mats)
    T.to_csv(OUT,index=False); M.to_csv(OUT_M,index=False)
    print("=== 各样本 × K 的树结构")
    print(T.to_string(index=False))
    print("\n=== 树拓扑分布（K=2 / K=3 / K=4）")
    for K in (2,3,4):
        x=T[T.K==K]
        if len(x): print(f"  K={K}: {x.topology.value_counts().to_dict()}")
    print(f"\n写出 {OUT}, {OUT_M}")

if __name__=="__main__": main()
