#!/usr/bin/env python3
"""
逐基因克隆 CN 的 HMM（按基因组距离加权耦合）

设计
----
状态  s = (C_A, C_B)，C_A,C_B ∈ {0..CMAX}，外加一个 AMP 状态（高拷贝）
发射  c̄_g | s  ~  N( w·C_A + (1−w)·C_B, σ_g² )
转移  P(变状态 | 相邻基因间距 d) = 1 − exp(−d / L)
      d 很小  → 耦合强（几乎必须同状态）
      d 很大  → 耦合消失（回到独立判断）
      （这正是你要求的：中间没有其它基因时，HMM 影响必须很小或为零）

输出
  data/panel27/hmm_gene_cn.csv      每基因：MAP 状态、后验置信度、该基因的 (C_A,C_B)
  data/panel27/hmm_summary.csv      每样本：CN 分布、AMP 数、平均置信度、平滑前后改变数
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT_G="data/panel27/hmm_gene_cn.csv"; OUT_S="data/panel27/hmm_summary.csv"
CMAX=3; AMP_CAP=20.0; LCORR=100e6    # 默认：CN 上限 3，耦合长度 100 Mb（跨臂基本独立，臂内强耦合）

def build_states(cmax):
    st=[(a,b) for a in range(cmax+1) for b in range(cmax+1)]
    st.append(("AMP","AMP"))          # 特殊状态
    return st

def main(L=LCORR):
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho_map=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    states=build_states(CMAX); S=len(states)
    ca_s=np.array([s[0] if isinstance(s[0],int) else np.nan for s in states],float)
    cb_s=np.array([s[1] if isinstance(s[1],int) else np.nan for s in states],float)
    is_amp=np.array([s[0]=="AMP" for s in states])

    genes=[]; summ=[]
    for s,d in R.groupby("sample"):
        rho=rho_map.get(s,np.nan)
        if not np.isfinite(rho) or s not in ak.index: continue
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        w=min(max(float(ak.loc[s,"w"]),0.15),0.85)
        dev=d.r.values-np.median(d.r.values)
        # σ：用相邻基因差分的 MAD 估计（乘回剂量尺度）
        dif=np.diff(dev); dif=dif[np.isfinite(dif)]
        sig_r=np.median(np.abs(dif-np.median(dif)))/0.6745/np.sqrt(2) if len(dif)>10 else 0.2
        sig_d=max(sig_r*2*np.log(2)/rho, 0.12)
        cbar=2.0+(2**dev-1)*2.0/rho     # c_med=2 -> D=2
        # 发射矩阵 (n, S)
        mu=np.where(is_amp, np.nan, w*ca_s+(1-w)*cb_s)
        E=np.zeros((len(d),S))
        for k in range(S):
            if is_amp[k]:
                E[:,k]=np.where(cbar>CMAX+0.5, 1.0/(1.0+np.abs(cbar-CMAX)), 1e-6)
            else:
                E[:,k]=np.exp(-0.5*((cbar-mu[k])/sig_d)**2)
        E=np.clip(E,1e-300,None)
        # 距离
        gap=np.full(len(d),np.inf)
        gap[1:]=np.where(d.chrnum.values[1:]==d.chrnum.values[:-1],
                         np.maximum(d.start.values[1:]-d.start.values[:-1],1.0), np.inf)
        # 前向-后向
        a=np.zeros((len(d),S)); a[0]=E[0]/E[0].sum()
        sc=np.zeros(len(d))
        for t in range(1,len(d)):
            eps=1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0
            eps=min(max(eps,0.0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            v=a[t-1]@T
            u=E[t]*v
            nrm=u.sum(); sc[t]=nrm
            a[t]=u/nrm if nrm>0 else E[t]/E[t].sum()
        b=np.zeros((len(d),S)); b[-1]=1.0
        for t in range(len(d)-2,-1,-1):
            eps=1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0
            eps=min(max(eps,0.0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            v=T@(E[t+1]*b[t+1]); nrm=v.sum()
            b[t]=v/nrm if nrm>0 else 1.0
        post=a*b; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        mapk=post.argmax(1); conf=post.max(1)
        g=d[["sample","gene","chr","chrnum","start","r"]].copy()
        g["w"]=round(w,3); g["cbar"]=np.round(cbar,2); g["sig"]=round(sig_d,3)
        g["CA"]=[states[k][0] if not is_amp[k] else -1 for k in mapk]
        g["CB"]=[states[k][1] if not is_amp[k] else -1 for k in mapk]
        g["is_amp"]=is_amp[mapk]
        g["post"]=np.round(conf,3)
        genes.append(g)
        ok=~is_amp[mapk]
        summ.append(dict(sample=s,rho=round(rho,3),w=round(w,3),sig=round(sig_d,3),
                         n=len(d),n_amp=int(is_amp[mapk].sum()),
                         mean_post=round(float(conf.mean()),3),
                         frac_post_gt08=round(float(np.mean(conf>0.8)),3),
                         med_CA=float(np.median(g.CA.values[ok])) if ok.sum() else np.nan,
                         med_CB=float(np.median(g.CB.values[ok])) if ok.sum() else np.nan,
                         pct_ca_eq_cb=round(float(np.mean(g.CA.values[ok]==g.CB.values[ok])),3)))
    G=pd.concat(genes,ignore_index=True); T=pd.DataFrame(summ)
    G.to_csv(OUT_G,index=False); T.to_csv(OUT_S,index=False)
    print(T.to_string(index=False))
    print(f"\n平均后验 {T.mean_post.median():.3f}；后验>0.8 的基因占比中位 {T.frac_post_gt08.median()*100:.0f}%")
    print(f"CA==CB 占比中位 {T.pct_ca_eq_cb.median()*100:.0f}%；AMP 数中位 {T.n_amp.median():.0f}")
    print(f"写出 {OUT_G} ({len(G)} 行), {OUT_S}")

if __name__=="__main__": main()
