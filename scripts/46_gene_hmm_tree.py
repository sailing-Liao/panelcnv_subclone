#!/usr/bin/env python3
"""
基因级 HMM，用「树 + clade」约束状态（支持 K=2/3/4）

状态 = 某个 clade 携带了一个 δ 拷贝改变
    C_k = 2 + δ·1[k ∈ clade]
所以状态数 = (clade 数) × |δ|，远少于 4^K。

输出: data/panel27/gene_cn_tree.csv / gene_cn_tree_summary.csv
"""
import itertools
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
TK="data/panel27/joint_v2.csv"
OUT_G="data/panel27/gene_cn_tree.csv"; OUT_S="data/panel27/gene_cn_tree_summary.csv"
OUT_P="data/panel27/gene_cn_prob.csv"
CMAX=6; L=100e6; SIG_FLOOR=0.08; P_FLOOR=0.03; MINCNT=2000
DELTAS=[-2,-1,1,2]

def leaves_of(tree):
    """从字符串形式 ((c1,c2),c3) 解析出叶数与结构（这里只要叶数）"""
    return tree.count("c")

def parse_clades(tstr):
    """把 ((c1,c2),c3) 解析成 clade 列表（0-based 下标；含空集）"""
    body=tstr.replace("c","")
    toks=[]; i=0
    while i<len(body):
        ch=body[i]
        if ch in "(),": toks.append(ch); i+=1
        elif ch.isdigit():
            j=i
            while j<len(body) and body[j].isdigit(): j+=1
            toks.append(int(body[i:j])-1); i=j
        else: i+=1
    cl=[]; idx=0
    def walk():
        nonlocal idx
        if toks[idx]=="(":
            idx+=1
            a=walk()
            assert toks[idx]==","; idx+=1
            b=walk()
            assert toks[idx]==")"; idx+=1
            u=a|b; cl.append(u); return u
        v=toks[idx]; idx+=1
        cl.append(frozenset([v])); return frozenset([v])
    walk()
    return sorted(set(cl)|{frozenset()}, key=lambda x:(len(x),sorted(x)))

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    TK_=pd.read_csv(TK)

    out=[]; summ=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        cand=TK_[TK_["sample"]==s]
        if not len(cand): continue
        pick=cand.iloc[0]
        # 与 50_pipeline 同一个规则：用证据强度而不是直接取最大
        d21=float(pick.test_K2-pick.test_K1); d32=float(pick.test_K3-pick.test_K2)
        K = 1 if d21<-10 else (3 if d32>10 else 2)
        tstr=str(getattr(pick,f"tree_K{K}"))
        w=np.array([float(x) for x in str(getattr(pick,f"w_K{K}")).split("/")])
        cl=parse_clades(tstr)
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        dev=d.r.values-np.median(d.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        # 状态：clade × delta（C = 2 + δ·1[k in clade]）
        states=[]
        for c in cl:
            if len(c)==0: states.append((tuple(2 for _ in range(K)), frozenset(), 0)); continue
            for dl in DELTAS:
                cc=tuple(2+dl if k in c else 2 for k in range(K))
                if all(0<=x<=CMAX for x in cc): states.append((cc,c,dl))
        mu=np.array([sum(w[k]*st[0][k] for k in range(K)) for st in states])
        S=len(states)
        E=np.exp(-0.5*((cbar[:,None]-mu[None,:])/sig[:,None])**2); E=np.clip(E,1e-300,None)
        gap=np.full(len(d),np.inf)
        gap[1:]=np.where(d.chrnum.values[1:]==d.chrnum.values[:-1],
                         np.maximum(d.start.values[1:]-d.start.values[:-1],1.0),np.inf)
        A=np.zeros((len(d),S)); A[0]=E[0]/max(E[0].sum(),1e-300)
        for t in range(1,len(d)):
            e=min(max(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e)*np.eye(S)+e*np.full((S,S),1.0/S)
            u=E[t]*(A[t-1]@T); A[t]=u/max(u.sum(),1e-300)
        B=np.zeros((len(d),S)); B[-1]=1.0
        for t in range(len(d)-2,-1,-1):
            e=min(max(max(1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e)*np.eye(S)+e*np.full((S,S),1.0/S)
            v=T@(E[t+1]*B[t+1]); B[t]=v/max(v.sum(),1e-300)
        post=A*B; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        mk=post.argmax(1); conf=post.max(1)
        g=d[["sample","gene","chr","start","r"]].copy()
        g["K"]=K; g["tree"]=tstr; g["w"]="/".join(f"{x:.2f}" for x in w)
        g["cbar"]=np.round(cbar,2); g["sig"]=np.round(sig,3)
        for k in range(K): g[f"C{k+1}"]=[states[j][0][k] for j in mk]
        g["carried_by"]=["+".join(str(x+1) for x in sorted(states[j][1])) or "无" for j in mk]
        g["delta"]=[states[j][2] for j in mk]
        g["post"]=np.round(conf,3)
        # 观测的混合 CN 超出状态空间上限 -> 不能给克隆 CN，标为不可判
        over=(cbar>CMAX+0.5)
        g["cbar_over_cmax"]=over.astype(int)
        for k in range(K):
            g.loc[over,f"C{k+1}"]=np.nan
        g.loc[over,"post"]=np.nan
        g.loc[over,"carried_by"]="超出CN范围"
        g.loc[over,"delta"]=np.nan
        out.append(g)
        summ.append(dict(sample=s,K=K,tree=tstr,
                         w="/".join(f"{x:.2f}" for x in w),
                         n=len(d),mean_post=round(float(conf.mean()),3),
                         pct_post80=round(float((conf>=0.8).mean()),3),
                         wmin=round(float(min(w)),3),
                         snr_min=round(float(min(w)/np.median(sig)),2),
                         pct_unchanged=round(100*float(np.mean([states[j][2]==0 for j in mk])),1)))
    G=pd.concat(out,ignore_index=True); S_=pd.DataFrame(summ)
    # ---- 边缘化得到每个克隆在每个基因上的 P(CN=c)
    probs=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        cand=TK_[TK_["sample"]==s]
        if not len(cand): continue
        pick=cand.iloc[0]
        # 与 50_pipeline 同一个规则：用证据强度而不是直接取最大
        d21=float(pick.test_K2-pick.test_K1); d32=float(pick.test_K3-pick.test_K2)
        K = 1 if d21<-10 else (3 if d32>10 else 2)
        tstr=str(getattr(pick,f"tree_K{K}"))
        w=np.array([float(x) for x in str(getattr(pick,f"w_K{K}")).split("/")])
        cl=parse_clades(tstr)
        d2=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        dev=d2.r.values-np.median(d2.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d2.count_T.values,1)+1/np.maximum(d2.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        states=[]
        for c in cl:
            if len(c)==0: states.append((tuple(2 for _ in range(K)),)); continue
            for dl in DELTAS:
                cc=tuple(2+dl if k in c else 2 for k in range(K))
                if all(0<=x<=CMAX for x in cc): states.append((cc,))
        mu=np.array([sum(w[k]*st[0][k] for k in range(K)) for st in states])
        Sx=len(states)
        E=np.exp(-0.5*((cbar[:,None]-mu[None,:])/sig[:,None])**2); E=np.clip(E,1e-300,None)
        gap=np.full(len(d2),np.inf)
        gap[1:]=np.where(d2.chrnum.values[1:]==d2.chrnum.values[:-1],
                         np.maximum(d2.start.values[1:]-d2.start.values[:-1],1.0),np.inf)
        A=np.zeros((len(d2),Sx)); A[0]=E[0]/max(E[0].sum(),1e-300)
        for t in range(1,len(d2)):
            e=min(max(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e)*np.eye(Sx)+e*np.full((Sx,Sx),1.0/Sx)
            u=E[t]*(A[t-1]@T); A[t]=u/max(u.sum(),1e-300)
        Bm=np.zeros((len(d2),Sx)); Bm[-1]=1.0
        for t in range(len(d2)-2,-1,-1):
            e=min(max(max(1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e)*np.eye(Sx)+e*np.full((Sx,Sx),1.0/Sx)
            v=T@(E[t+1]*Bm[t+1]); Bm[t]=v/max(v.sum(),1e-300)
        post=A*Bm; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        for k in range(K):
            M=np.zeros((Sx,CMAX+1))
            for j,st in enumerate(states): M[j,st[0][k]]=1.0
            P=post@M                      # (n, CMAX+1)
            mean=(P*np.arange(CMAX+1)).sum(1)
            ent=-(np.where(P>0,P*np.log(P+1e-300),0)).sum(1)
            for i in range(len(d2)):
                row=dict(sample=s,gene=d2.gene.values[i],clone=k+1,
                         w=round(float(w[k]),2))
                over = cbar[i] > CMAX+0.5
                for c in range(CMAX+1):
                    row[f"P_CN{c}"]= (np.nan if over else round(float(P[i,c]),3))
                row["mean_CN"]= (np.nan if over else round(float(mean[i]),2))
                row["entropy"]= (np.nan if over else round(float(ent[i]),3))
                row["over_CN_range"]= int(over)
                probs.append(row)
            if k==K-1:
                # 所有克隆同时为 CN=0 的联合概率（直接从状态后验算）
                Mj=np.zeros(Sx)
                for j,st in enumerate(states):
                    if all(st[0][kk]==0 for kk in range(K)): Mj[j]=1.0
                pj=post@Mj
                for i in range(len(d2)):
                    probs[-len(d2)+i]["P_all_CN0"]=round(float(pj[i]),3)
    pd.DataFrame(probs).to_csv(OUT_P,index=False)
    G.to_csv(OUT_G,index=False); S_.to_csv(OUT_S,index=False)
    print(S_.to_string(index=False))
    print(f"\n平均后验 {S_.mean_post.median():.3f}；后验>=0.8 占比 {S_.pct_post80.median()*100:.0f}%")
    print(f"K 分布: {S_.K.value_counts().sort_index().to_dict()}")
    print(f"写出 {OUT_G} ({len(G)} 行)")
    print(f"写出 {OUT_P}（每基因每克隆的 P(CN=0..{CMAX})）")

if __name__=="__main__": main()
