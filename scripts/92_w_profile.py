#!/usr/bin/env python3
"""画出 w 的似然剖面：固定 K=2，每个基因挑最优状态，扫 w"""
import numpy as np, pandas as pd
from scipy.special import gammaln
KAPPA=60.0
def bb(a_,n_,p,k=KAPPA):
    p=np.clip(p,1e-6,1-1e-6); al=p*k; be=(1-p)*k
    return (gammaln(n_+1)-gammaln(a_+1)-gammaln(n_-a_+1)+gammaln(a_+al)-gammaln(al)
            +gammaln(n_-a_+be)-gammaln(be)-gammaln(n_+al+be)+gammaln(al+be))
def states_K2(CMAX=12):
    out={}
    for dr in range(-2,3):
        for d1 in range(-2,3):
            for d2 in range(-2,3):
                C=(2+dr+d1,2+dr+d2)
                if any(c<0 or c>CMAX for c in C): continue
                nch=sum(1 for x in (dr,d1,d2) if x!=0)
                if C not in out or nch<out[C]: out[C]=nch
    return out
if __name__=="__main__":
    R=pd.read_csv("data/panel27/r_matrix_fixed.tsv",sep="\t")
    B=pd.read_csv("data/external/baf_sites_27.tsv",sep="\t")
    B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    J=pd.read_csv("data/panel27/joint_v2.csv").set_index("sample")
    ST=states_K2(); ALL=list(ST.items())
    for s in J.index:
        d=R[(R.pair_id==s)&(R.flag=="ok")].copy()
        if len(d)<50: continue
        Rp=float(J.loc[s,"rho"])
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(0.08**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s].groupby("gene")
        prof={}
        for w1 in np.arange(0.1,0.91,0.1):
            w=np.array([w1,1-w1]); tot=0.0
            for g,i in gd.items():
                cand=[(C,nch) for C,nch in ALL if abs(float(w@np.array(C))-cbar[i])<=1.5] or ALL
                best=-1e300
                for C,nch in cand:
                    Cb=float(w@np.array(C))
                    dep=-0.5*((cbar[i]-Cb)/sig[i])**2-np.log(sig[i])
                    bl=-1e300
                    for h1 in range(C[0]+1):
                        for h2 in range(C[1]+1):
                            H1=w[0]*h1+w[1]*h2; D=2*(1-Rp)+Rp*Cb
                            p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cb-H1))/D
                            v=dep
                            if g in bs.groups:
                                sub=bs.get_group(g)
                                a_=sub.alt.values.astype(int); n_=sub.depth.values.astype(int)
                                v+=float(np.sum(np.logaddexp(bb(a_,n_,p1),bb(a_,n_,p2))-np.log(2)))
                            v-=0.60*nch
                            if v>bl: bl=v
                    if bl>best: best=bl
                tot+=best
            prof[round(w1,2)]=tot
        best_w=max(prof,key=prof.get); worst_w=min(prof,key=prof.get)
        print(f"{s}: 最优 {best_w:.1f}/{1-best_w:.1f}  最差 {worst_w:.1f}/{1-worst_w:.1f}  "
              f"差距 {prof[best_w]-prof[worst_w]:.1f}")
