#!/usr/bin/env python3
"""
树约束的基因级分配 + 用全基因组反过来定树的朝向

思想
----
若克隆 X 是 Y 的祖先（events(X) ⊂ events(Y)），则
    "X 有、Y 没有" 的改变是不可能的（Y 必然继承了 X 的一切）
    "Y 有、X 没有" 的改变是可能的（Y 后来获得）
所以 X 为祖先时，允许的子集只有  {∅, {Y}, {X,Y}}，禁止 {X}。

对 K=2 只有两种朝向：
    A 祖先 -> 禁止 "仅 A 改变" (CA≠2 且 CB=2)
    B 祖先 -> 禁止 "仅 B 改变" (CB≠2 且 CA=2)

用全基因组（不只是 18% 先验）分别算两种朝向的似然，取更优者。
这就是"用树约束分解、再用全基因组反过来定树"的闭环。

输出: data/panel27/tree_constrained.csv / tree_orientation.csv
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
TREE="data/panel27/tree_fit.csv"; AK="data/panel27/adaptive_k_v2.csv"
OUT="data/panel27/tree_orientation.csv"; OUT_G="data/panel27/tree_constrained.csv"
CMAX=3; L=100e6; SIG_FLOOR=0.08; P_FLOOR=0.03; MINCNT=2000

def hmm_logpost(cbar, sig, states, w, gap):
    """返回 (log 似然, MAP 状态下标, 后验)"""
    S=len(states)
    ca=np.array([s[0] for s in states],float); cb=np.array([s[1] for s in states],float)
    mu=w*ca+(1-w)*cb
    E=np.exp(-0.5*((cbar[:,None]-mu[None,:])/sig[:,None])**2)
    E=np.clip(E,1e-300,None)
    n=len(cbar)
    A=np.zeros((n,S)); nrm=E[0].sum(); A[0]=E[0]/max(nrm,1e-300)
    logev=np.log(max(nrm,1e-300))
    for t in range(1,n):
        e=min(max(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0),0.999)
        T=(1-e)*np.eye(S)+e*np.full((S,S),1.0/S)
        u=E[t]*(A[t-1]@T); nrm=u.sum(); A[t]=u/max(nrm,1e-300)
        logev+=np.log(max(nrm,1e-300))
    B=np.zeros((n,S)); B[-1]=1.0
    for t in range(n-2,-1,-1):
        e=min(max(max(1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0,P_FLOOR),0),0.999)
        T=(1-e)*np.eye(S)+e*np.full((S,S),1.0/S)
        v=T@(E[t+1]*B[t+1]); B[t]=v/max(v.sum(),1e-300)
    post=A*B; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
    return float(logev), post.argmax(1), post

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    tr=pd.read_csv(TREE); tr=tr[tr.K==2].set_index("sample")

    base=[(c,2) for c in range(CMAX+1)]            # 仅 B 改变 / 都不变
    Aonly=[(c,2) for c in range(CMAX+1)]           # 仅 A 改变
    Bonly=[(2,c) for c in range(CMAX+1)]           # 仅 B 改变
    both=[(a,b) for a in range(CMAX+1) for b in range(CMAX+1)]

    rows=[]; genes=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in tr.index: continue
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        w=float(str(tr.loc[s,"w"]).split("/")[0])
        w=min(max(w,0.10),0.90)
        dev=d.r.values-np.median(d.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gap=np.full(len(d),np.inf)
        gap[1:]=np.where(d.chrnum.values[1:]==d.chrnum.values[:-1],
                         np.maximum(d.start.values[1:]-d.start.values[:-1],1.0),np.inf)
        st_full=[(a,b) for a in range(CMAX+1) for b in range(CMAX+1)]
        st_Aanc=[x for x in st_full if not (x[0]!=2 and x[1]==2)]   # 禁止"仅A改变"
        st_Banc=[x for x in st_full if not (x[1]!=2 and x[0]==2)]   # 禁止"仅B改变"
        ll_free,_,_=hmm_logpost(cbar,sig,st_full,w,gap)
        ll_A,mapA,postA=hmm_logpost(cbar,sig,st_Aanc,w,gap)
        ll_B,mapB,postB=hmm_logpost(cbar,sig,st_Banc,w,gap)
        # 先验：事件矩阵里哪个克隆有更多私有事件 -> 它是后代
        priv=str(tr.loc[s,"private"])
        best=("A祖先" if ll_A>=ll_B else "B祖先", max(ll_A,ll_B))
        rows.append(dict(sample=s,w=w,ll_free=round(ll_free,1),
                         ll_Aanc=round(ll_A,1),ll_Banc=round(ll_B,1),
                         prefer=best[0],gain=round(best[1]-min(ll_A,ll_B),1),
                         prior_private=priv,
                         # private=[n1,n2]；私有事件为 0 的克隆是祖先
                         prior_impl=("A祖先" if priv.startswith("[0,") else
                                     ("B祖先" if priv.startswith("[") and
                                      str(priv).split(",")[1].strip().startswith("0") else "?"))))
        st=st_Aanc if best[0]=="A祖先" else st_Banc
        _,mp,po=hmm_logpost(cbar,sig,st,w,gap)
        g=d[["sample","gene","chr","start","r"]].copy()
        g["cbar"]=np.round(cbar,2)
        g["CA"]=[st[k][0] for k in mp]; g["CB"]=[st[k][1] for k in mp]
        g["post"]=np.round(po.max(1),3)
        g["sig"]=np.round(sig,3)
        genes.append(g)
    T=pd.DataFrame(rows); G=pd.concat(genes,ignore_index=True)
    T.to_csv(OUT,index=False); G.to_csv(OUT_G,index=False)
    print(T.to_string(index=False))
    print(f"\n全基因组偏好: {T.prefer.value_counts().to_dict()}")
    agree=(T.prefer==T.prior_impl).sum()
    print(f"与先验事件推断一致: {agree}/{len(T)}")
    print(f"平均似然增益: {T.gain.mean():.0f}")
    print(f"写出 {OUT}, {OUT_G}")

if __name__=="__main__": main()
