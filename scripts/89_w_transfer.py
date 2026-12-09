#!/usr/bin/env python3
"""
反向验证：留出区段，比较三种 w 的预测能力

问题
  现在 w 只由事件层估出，从来没被"先验外基因"检验或更新过。
  这个实验回答：先验外的基因能不能反过来修正 w，修正后预测是否更好。

做法
  1. 按染色体把事件分成两半（偶数/奇数染色体）
  2. 在 A 半上拟合 w（K=2，用同一套模型）
  3. 用三种 w 去预测 B 半的似然：
       a) w_A        —— 从 A 半拟合的（可迁移性）
       b) w_full     —— 用全部事件拟合的（上界参照）
       c) w=(1.0,)   —— K=1（单克隆）
  4. 比较三者在 B 半上的 log 似然

输出 data/panel27/w_transfer.csv
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/w_transfer.csv"
SIG_FLOOR=0.08; MINCNT=2000; KAPPA=60.0; CMAX=8; WSTEP=0.10; WMIN=0.10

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
    return float(np.sum(np.logaddexp(l1,l2)-np.log(2)))
def states_K2(CMAX_=CMAX):
    return [(a,b) for a in range(CMAX_+1) for b in range(CMAX_+1)]
def states_K3(CMAX_=5):
    return [(a,b,c) for a in range(CMAX_+1) for b in range(CMAX_+1) for c in range(CMAX_+1)]
def fit_w(evs,Rp,states,wgrid):
    K=len(wgrid[0])
    best=(-1e300,None)
    for w in wgrid:
        tot=0.0
        for e in evs:
            b=-1e300
            for C in states:
                Cbar=sum(w[k]*C[k] for k in range(K))
                if abs(Cbar-e["cn"])>4*e["sig"]+1.0: continue
                ll=-0.5*((e["cn"]-Cbar)/e["sig"])**2-np.log(e["sig"])
                D=2*(1-Rp)+Rp*Cbar
                hs={0.0}
                for k in range(K):
                    contrib={round(w[k]*h,5) for h in range(0,C[k]+1)}
                    hs={round(a+b,5) for a in hs for b in contrib}
                for H1 in hs:
                    p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cbar-H1))/D
                    v=ll+baf_ll(e["alt"],e["n"],p1,p2)
                    if v>b: b=v
            tot+=b
        if tot>best[0]: best=(tot,w)
    return best

def predict(evs,Rp,states,w):
    K=len(w); tot=0.0
    for e in evs:
        b=-1e300
        for C in states:
            Cbar=sum(w[k]*C[k] for k in range(K))
            if abs(Cbar-e["cn"])>4*e["sig"]+1.0: continue
            ll=-0.5*((e["cn"]-Cbar)/e["sig"])**2-np.log(e["sig"])
            D=2*(1-Rp)+Rp*Cbar
            hs={0.0}
            for k in range(K):
                contrib={round(w[k]*h,5) for h in range(0,C[k]+1)}
                hs={round(a+b,5) for a in hs for b in contrib}
            for H1 in hs:
                p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cbar-H1))/D
                v=ll+baf_ll(e["alt"],e["n"],p1,p2)
                if v>b: b=v
        tot+=b
    return tot

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    ST=states_K2(); WG=comps(2)
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s]
        evs=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            sub=bs[bs.gene.isin(gs)]
            evs.append(dict(chr=str(d.chr.values[idx[0]]),cn=float(cbar[idx].mean()),
                            sig=float(np.mean(sig[idx])),
                            alt=sub.alt.values.astype(int),n=sub.depth.values.astype(int)))
        if len(evs)<8: continue
        chrs=sorted(set(e["chr"] for e in evs))
        halfA=set(chrs[0::2]); halfB=set(chrs[1::2])
        A=[e for e in evs if e["chr"] in halfA]; Bs=[e for e in evs if e["chr"] in halfB]
        if len(A)<4 or len(Bs)<4: continue
        _,wA=fit_w(A,Rp,ST,WG)
        _,wF=fit_w(evs,Rp,ST,WG)
        if wA is None or wF is None: continue
        ll_wA=predict(Bs,Rp,ST,wA)
        ll_wF=predict(Bs,Rp,ST,wF)
        ll_k1=predict(Bs,Rp,ST,(1.0,1e-9))
        ST3=states_K3(); WG3=comps(3)
        _,wA3=fit_w(A,Rp,ST3,WG3)
        ll_wA3=predict(Bs,Rp,ST3,wA3) if wA3 is not None else -1e300
        rows.append(dict(sample=s,rho=round(Rp,3),n_A=len(A),n_B=len(Bs),
                         w_A="/".join(f"{x:.2f}" for x in wA),
                         w_full="/".join(f"{x:.2f}" for x in wF),
                         ll_wA=round(ll_wA,1),ll_wFull=round(ll_wF,1),ll_K1=round(ll_k1,1),
                         ll_K3=round(ll_wA3,1),
                         d_AFull=round(ll_wA-ll_wF,1),d_AK1=round(ll_wA-ll_k1,1),
                         d_K3K2=round(ll_wA3-ll_wA,1)))
        print(f"  {s}  A半 w={wA[0]:.2f}/{wA[1]:.2f}  full w={wF[0]:.2f}/{wF[1]:.2f}  "
              f"B半似然: wA={ll_wA:.0f} full={ll_wF:.0f} K1={ll_k1:.0f}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    print("\n=== 汇总（在留出的 B 半上）")
    print(f"  w_A 比 w_full 差多少: 中位 {T.d_AFull.median():.1f}  (越接近 0 说明 w 越可迁移)")
    print(f"  w_A 比 K=1 好多少:    中位 {T.d_AK1.median():.1f}  (正数说明两克隆确实优于单克隆)")
    print(f"  w_A 优于 K=1 的样本: {int((T.d_AK1>0).sum())}/{len(T)}")
    print(f"  w_full 优于 K=1 的样本: {int((T.ll_wFull>T.ll_K1).sum())}/{len(T)}")
    print()
    print(f"  K=3(在A半拟合) 比 K=2 好多少: 中位 {T.d_K3K2.median():.1f}")
    print(f"  K=3 优于 K=2 的样本: {int((T.d_K3K2>0).sum())}/{len(T)}")
    print(f"  K=3 强证据(>10)的样本: {int((T.d_K3K2>10).sum())}/{len(T)}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
