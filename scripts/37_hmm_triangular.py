#!/usr/bin/env python3
"""
三角约束 + 距离加权 HMM + 歧义集合输出

1. 三角约束：只保留 c_A >= c_B 的状态（两个克隆可互换 -> 固定顺序）
   状态数从 16 降到 10（另加 AMP）
2. 输出歧义集合：后验累计 >=80% 的所有状态
   例：某个基因 (4,1) 0.31 / (3,2) 0.28 / (2,3) 0.22 -> 报 "(4,1)/(3,2)/(2,3) 都可能"
3. 重点检查 (0,0)/(1,0)/(2,0)：纯合缺失/半合缺失是否足够显著
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT_G="data/panel27/hmm_tri_gene.csv"; OUT_S="data/panel27/hmm_tri_summary.csv"
CMAX=3; LCORR=100e6; CUM=0.80; SIG_FLOOR=0.08; P_FLOOR=0.03

def main(L=LCORR):
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    # 额外质控：计数太低的基因 r 极不稳定（如 GATA4 584/806、HLA-C 328/72）
    MINCNT=2000
    R=R[(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    states=[(a,b) for a in range(CMAX+1) for b in range(a+1)]+[("AMP","AMP")]
    S=len(states)
    ca=np.array([s[0] if isinstance(s[0],int) else np.nan for s in states],float)
    cb=np.array([s[1] if isinstance(s[1],int) else np.nan for s in states],float)
    amp=np.array([s[0]=="AMP" for s in states])
    lab=[f"({int(a)},{int(b)})" if isinstance(a,int) else "AMP" for a,b in states]

    out=[]; summ=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in ak.index: continue
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        w=min(max(float(ak.loc[s,"w"]),0.15),0.85)
        dev=d.r.values-np.median(d.r.values)
        # 逐基因 sigma：计数泊松项 + 过散下限
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig_r=np.sqrt(SIG_FLOOR**2+poisson**2)
        sig_d=sig_r*2*np.log(2)/Rp
        cbar=2.0+(2**dev-1)*2.0/Rp
        mu=np.where(amp,np.nan,w*ca+(1-w)*cb)
        E=np.zeros((len(d),S))
        for k in range(S):
            if amp[k]: E[:,k]=np.where(cbar>CMAX+0.5,1.0/(1.0+np.abs(cbar-CMAX)),1e-6)
            else: E[:,k]=np.exp(-0.5*((cbar-mu[k])/sig_d)**2)
        E=np.clip(E,1e-300,None)
        gap=np.full(len(d),np.inf)
        gap[1:]=np.where(d.chrnum.values[1:]==d.chrnum.values[:-1],
                         np.maximum(d.start.values[1:]-d.start.values[:-1],1.0),np.inf)
        a=np.zeros((len(d),S)); a[0]=E[0]/max(E[0].sum(),1e-300)
        for t in range(1,len(d)):
            eps=min(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            u=E[t]*(a[t-1]@T); a[t]=u/max(u.sum(),1e-300)
        b=np.zeros((len(d),S)); b[-1]=1.0
        for t in range(len(d)-2,-1,-1):
            eps=min(max(1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0,P_FLOOR),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            v=T@(E[t+1]*b[t+1]); b[t]=v/max(v.sum(),1e-300)
        post=a*b; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        mk=post.argmax(1); conf=post.max(1)
        order=np.argsort(-post,axis=1)
        cum=np.cumsum(np.take_along_axis(post,order,axis=1),axis=1)
        nset=(cum<CUM).sum(1)+1
        sets=["/".join(lab[order[i,k]] for k in range(nset[i])) for i in range(len(d))]
        top2=[f"{lab[order[i,0]]}:{post[i,order[i,0]]:.2f}/{lab[order[i,1]]}:{post[i,order[i,1]]:.2f}"
              for i in range(len(d))]
        g=d[["sample","gene","chr","chrnum","start","r"]].copy()
        g["w"]=round(w,3); g["cbar"]=np.round(cbar,2); g["sig"]=np.round(sig_d,3)
        g["CA"]=[states[k][0] if not amp[k] else -1 for k in mk]
        g["CB"]=[states[k][1] if not amp[k] else -1 for k in mk]
        g["is_amp"]=amp[mk]; g["post"]=np.round(conf,3)
        g["n_ambig"]=nset; g["ambig_set"]=sets; g["top2"]=top2
        out.append(g)
        # 关键三类
        v=(g.CA.values,g.CB.values)
        hom=(g.CA.values==0)&(g.CB.values==0)
        half=(g.CA.values==1)&(g.CB.values==0)
        two0=(g.CA.values==2)&(g.CB.values==0)
        summ.append(dict(sample=s,rho=round(Rp,3),w=round(w,3),n=len(d),
                         mean_post=round(float(conf.mean()),3),
                         mean_ambig=round(float(nset.mean()),2),
                         uniq=round(float(np.mean(nset==1)),3),
                         n_homdel=int(hom.sum()),conf_homdel=round(float(conf[hom].mean()),3) if hom.sum() else np.nan,
                         n_halfdel=int(half.sum()),conf_halfdel=round(float(conf[half].mean()),3) if half.sum() else np.nan,
                         n_2_0=int(two0.sum()),conf_2_0=round(float(conf[two0].mean()),3) if two0.sum() else np.nan))
    G=pd.concat(out,ignore_index=True); T=pd.DataFrame(summ)
    G.to_csv(OUT_G,index=False); T.to_csv(OUT_S,index=False)
    print(T.to_string(index=False))
    print(f"\n平均后验 {T.mean_post.median():.3f}；平均歧义状态数 {T.mean_ambig.median():.2f}；唯一解占比 {T.uniq.median()*100:.0f}%")
    print(f"\n=== 三类明确事件")
    print(f"(0,0) 纯合缺失：共 {T.n_homdel.sum()} 个基因，平均后验 {T.conf_homdel.mean():.3f}")
    print(f"(1,0) 半合缺失：共 {T.n_halfdel.sum()} 个，平均后验 {T.conf_halfdel.mean():.3f}")
    print(f"(2,0) 两拷贝丢失：共 {T.n_2_0.sum()} 个，平均后验 {T.conf_2_0.mean():.3f}")

if __name__=="__main__": main()
