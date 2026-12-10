#!/usr/bin/env python3
"""
基因级推断 v5 —— 回到主线

主线
  1. 事件层（85）已经估出 w（克隆比例）。**这里固定 w，不再动它。**
  2. 对**每一个基因**（全 520 个，不管在不在先验里），用自己的
     深度观测（该基因的 r）和 SNP BAF（该基因上的杂合位点）推断克隆 CN。
  3. 先验的作用：给每个基因一个「状态先验」——
     在事件里的基因，倾向事件给的方向和拷贝数；不在事件里的基因，倾向 CN=2。
     它是先验，不是硬约束，数据可以推翻它。
  4. **永远输出 P(CN)**，不写"不能判"。分不清就同时给候选状态和概率。

状态
  与 85 同一套：树节点 delta -> 克隆 CN 向量 (C_1..C_K)
  发射 = 深度（该基因）+ 逐 SNP BAF（该基因的位点，未定相 50/50）
  转移 = 相邻基因距离加权（100 Mb 尺度）

输出
  data/panel27/gene_cn_prob_v5.csv     每基因每克隆 P(CN=0..CMAX)
  data/panel27/gene_state_v5.csv       每基因的候选状态与概率（top3）
  data/panel27/gene_hmm_v5_summary.csv 每样本汇总
"""
import itertools, os, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
JT="data/panel27/joint_v2.csv"
OUTP="data/panel27/gene_cn_prob_v5.csv"; OUTS="data/panel27/gene_state_v5.csv"
OUTM="data/panel27/gene_hmm_v5_summary.csv"
SIG_FLOOR=0.08; MINCNT=2000; KAPPA=60.0
CMAX2=12      # K<=2 时的单克隆 CN 上限
CMAX3=8       # K=3 时（状态数爆炸）的更大上限
CMAX_OUT=max(CMAX2,CMAX3)   # 输出列统一到这个宽度
L_MB=100.0; P_FLOOR=0.03
LAM_PRIOR=float(os.environ.get("LAM_PRIOR","1.0")) # 先验权重（高斯，约束平均 CN）
SIG_PRIOR=0.6 # 先验在"平均 CN"上的不确定度
LAM_TREE=float(os.environ.get("LAM_TREE","0.60"))   # 树先验：惩罚「树上最少改变次数」，依赖拓扑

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
def parse_tree(s):
    i=0
    def parse():
        nonlocal i
        if s[i]=='(':
            i+=1; a=parse(); i+=1; b=parse(); i+=1
            return (a,b)
        j=i
        while i<len(s) and s[i] not in '),': i+=1
        return int(s[j:i].strip().lstrip('c'))-1
    return parse()
def bb(a_,n_,p,kappa=KAPPA):
    p=np.clip(p,1e-6,1-1e-6); al=p*kappa; be=(1-p)*kappa
    return (gammaln(n_+1)-gammaln(a_+1)-gammaln(n_-a_+1)
            +gammaln(a_+al)-gammaln(al)+gammaln(n_-a_+be)-gammaln(be)
            -gammaln(n_+al+be)+gammaln(al+be))
def baf_ll(alt,n,p1,p2):
    if n.size==0: return 0.0
    l1=bb(alt,n,p1); l2=bb(alt,n,p2)
    return float(np.sum(np.logaddexp(l1,l2)-np.log(2)))

def build_states(tree,CMAX_):
    """返回 (状态列表, 每个状态在【该拓扑】上最少需要几次非零 delta)
    这个量依赖拓扑：同一组终态 CN，在不同拓扑下需要的改变次数不同。
    """
    nodes,paths=node_paths(tree); nn=len(nodes); K=len(paths)
    best={}
    for dv in itertools.product(range(-2,CMAX_-2+1),repeat=nn):
        C=tuple(2+sum(dv[i] for i in paths[k]) for k in range(K))
        if any(c<0 or c>CMAX_ for c in C): continue
        nch=sum(1 for x in dv if x!=0)
        if C not in best or nch<best[C]: best[C]=nch
    st=sorted(best)
    return st, np.array([best[c] for c in st])

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    JTd=pd.read_csv(JT).set_index("sample")
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    # 基因 -> (方向, 事件id)；同一基因在多个事件里取第一个
    gdir={}; gev={}; gmu={}
    for r in P.itertuples():
        et=str(r.etype); d=1 if et in ("amp","gain") else (-1 if et in ("del","loss") else 0)
        # 先验分三种：
        #   A. 有 scDNA 的 cn+frac -> 高斯，中心 = 混合 CN（携带克隆 CN 按比例换算）
        #   B. 只有方向        -> 单边软约束（只要在正确的一侧就无惩罚），
        #                         **不给中心**，避免"缺失事件却偏向 CN=1.7"这种错误
        #   C. 先验未覆盖      -> 背景高斯，中心 2
        if np.isfinite(r.cn) and np.isfinite(r.frac):
            mu = 2.0 + float(r.frac)*(float(r.cn)-2.0)
        else:
            mu = None
        for g in str(r.genes).split(";"):
            if g and g not in gdir: gdir[g]=d; gev[g]=r.event_id; gmu[g]=mu
    prob_rows=[]; state_rows=[]; summ=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in JTd.index: continue
        row=JTd.loc[s]
        d21=float(row.test_K2-row.test_K1); d32=float(row.test_K3-row.test_K2)
        K = 1 if d21<-10 else (3 if d32>10 else 2)
        tree=parse_tree(str(row[f"tree_K{K}"]))
        w=np.array([float(x) for x in str(row[f"w_K{K}"]).split("/")])
        CMAX_ = CMAX2 if K<=2 else CMAX3
        states,nchg=build_states(tree,CMAX_)
        S=len(states)
        Cmat=np.array(states)                        # (S,K)
        Cbar=Cmat@w                                  # (S,)
        # 每个状态的所有 H1（单倍型加权和）
        H_map=[]
        for C in states:
            hs={0.0}
            for k in range(K):
                contrib={round(w[k]*h,5) for h in range(0,C[k]+1)}
                hs={round(a+b,5) for a in hs for b in contrib}
            H_map.append(sorted(hs))
        # 全局 (Cbar,H1) 唯一表
        pairs=sorted({(round(Cbar[i],5),h) for i in range(S) for h in H_map[i]})
        PA=np.array([p[0] for p in pairs]); PH=np.array([p[1] for p in pairs])
        idx_of={p:i for i,p in enumerate(pairs)}
        Hidx=[np.array([idx_of[(round(Cbar[i],5),h)] for h in H_map[i]]) for i in range(S)]
        # 逐基因发射
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gb=B[B["sample"]==s].groupby("gene")
        genes=d.gene.values; order=np.lexsort((d.start.values,d.chrnum.values))
        n=len(genes)
        E=np.full((n,S),-1e300)
        D_bar=2*(1-Rp)+Rp*PA
        p1_all=((1-Rp)+Rp*PH)/D_bar; p2_all=((1-Rp)+Rp*(PA-PH))/D_bar
        for gi_i in range(n):
            g=genes[gi_i]
            # 深度项：每个状态
            llcn=-0.5*((cbar[gi_i]-Cbar)/sig[gi_i])**2-np.log(sig[gi_i])
            # SNP 项：每个 (Cbar,H1) 对
            if g in gb.groups:
                sub=gb.get_group(g)
                alt=sub.alt.values.astype(int); nn_=sub.depth.values.astype(int)
                l1=bb(alt[:,None],nn_[:,None],p1_all[None,:])
                l2=bb(alt[:,None],nn_[:,None],p2_all[None,:])
                Lb=np.sum(np.logaddexp(l1,l2)-np.log(2),axis=0)
            else:
                Lb=np.zeros(len(pairs))
            for i in range(S):
                E[gi_i,i]=llcn[i]+Lb[Hidx[i]].max()
            # 先验 1
            mu=gmu.get(g,2.0); dd=gdir.get(g,0)
            if mu is not None:
                E[gi_i]-=0.5*LAM_PRIOR*((Cbar-mu)/SIG_PRIOR)**2          # A: 高斯
            elif dd!=0:
                wrong=np.clip(-(Cbar-2.0)*dd,0,None)                      # B: 单边软约束
                E[gi_i]-=LAM_PRIOR*wrong**2
            else:
                E[gi_i]-=0.5*LAM_PRIOR*((Cbar-2.0)/SIG_PRIOR)**2          # C: 背景

            # 先验 2：树简约——惩罚该终态在【这个拓扑】上最少需要的改变次数
            E[gi_i]-=LAM_TREE*nchg
        # HMM 沿基因组顺序（用 order 重排）
        Eo=E[order]; go=genes[order]
        chr_o=d.chrnum.values[order]; pos_o=d.start.values[order]
        gaps=np.full(n,np.inf)
        gaps[1:]=np.where(chr_o[1:]==chr_o[:-1],np.maximum(pos_o[1:]-pos_o[:-1],1.0),np.inf)
        A=np.zeros((n,S)); A[0]=np.exp(Eo[0]-Eo[0].max()); A[0]/=A[0].sum()
        for t in range(1,n):
            e_=min(max(max(1-np.exp(-gaps[t]/(L_MB*1e6)) if np.isfinite(gaps[t]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e_)*np.eye(S)+e_*np.full((S,S),1.0/S)
            v=(A[t-1]@T)*np.exp(Eo[t]-Eo[t].max()); A[t]=v/max(v.sum(),1e-300)
        Bm=np.zeros((n,S)); Bm[-1]=1.0
        for t in range(n-2,-1,-1):
            e_=min(max(max(1-np.exp(-gaps[t+1]/(L_MB*1e6)) if np.isfinite(gaps[t+1]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e_)*np.eye(S)+e_*np.full((S,S),1.0/S)
            v=T@(np.exp(Eo[t+1]-Eo[t+1].max())*Bm[t+1]); Bm[t]=v/max(v.sum(),1e-300)
        post=A*Bm; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        # 还原到原始基因顺序
        post_full=np.zeros((n,S)); post_full[order]=post
        for gi_i in range(n):
            g=genes[gi_i]; pr=post_full[gi_i]
            for k in range(K):
                pcn=np.array([pr[Cmat[:,k]==c].sum() for c in range(CMAX_+1)])
                r_=dict(sample=s,gene=g,clone=k+1,w=round(float(w[k]),3),
                        K=K,tree=str(row[f"tree_K{K}"]),rho=round(Rp,3),
                        cbar=round(float(cbar[gi_i]),3),sig=round(float(sig[gi_i]),3),
                        event_id=gev.get(g,"(先验未覆盖)"),
                        prior_dir=gdir.get(g,0))
                # 统一输出 CMAX_OUT+1 列，超出该样本状态空间的部分记 0
                for c in range(CMAX_OUT+1):
                    r_[f"P_CN{c}"]=round(float(pcn[c]),4) if c<=CMAX_ else 0.0
                r_["mean_CN"]=round(float((pcn*np.arange(CMAX_+1)).sum()),3)
                # 观测超出状态空间上限时，给出「如果这个克隆独自携带全部超额」的隐含 CN
                excess=cbar[gi_i]-2.0
                r_["cbar_excess"]=round(float(excess),2)

                # 边界诊断：观测落在状态空间之外
                up=cbar[gi_i]>CMAX_+0.5; lo=cbar[gi_i]<-0.5
                r_["bound"]=("upper" if up else ("lower" if lo else ""))
                r_["beyond_cap"]=int(up)
                r_["below_floor"]=int(lo)
                r_["model_misfit"]=int(up or lo)
                en=-(np.where(pcn>0,pcn*np.log(pcn+1e-300),0)).sum()
                r_["entropy"]=round(float(en),3)
                prob_rows.append(r_)
            # 候选状态 top3
            top=np.argsort(-pr)[:3]
            excess=float(cbar[gi_i]-2.0)
            rec=dict(sample=s,gene=g,K=K,event_id=gev.get(g,"(先验未覆盖)"),
                     cbar=round(float(cbar[gi_i]),3),
                     # 隐含 CN 放在基因级：假设【权重最大的克隆】独自携带全部超额
                     implied_CN=round(float(2.0+excess/max(w.max(),1e-6)),2) if excess>CMAX_-2 else round(float(cbar[gi_i]),2),
                     implied_assume=f"w_max={w.max():.2f}",
                     **{f"top1_C{k+1}":states[top[0]][k] for k in range(K)},
                     p1=round(float(pr[top[0]]),4),
                     **{f"top2_C{k+1}":states[top[1]][k] for k in range(K)},
                     p2=round(float(pr[top[1]]),4),
                     **{f"top3_C{k+1}":states[top[2]][k] for k in range(K)},
                     p3=round(float(pr[top[2]]),4),
                     rest_mass=round(float(1.0-pr[top[0]]-pr[top[1]]-pr[top[2]]),4),
                     # 与概率表一致的失配标记；p1 在此为【条件概率】，仅在有界状态空间内有效
                     bound=("upper" if cbar[gi_i]>CMAX_+0.5 else ("lower" if cbar[gi_i]<-0.5 else "")),
                     model_misfit=int(cbar[gi_i]>CMAX_+0.5 or cbar[gi_i]<-0.5),
                     p1_conditional=int(cbar[gi_i]>CMAX_+0.5 or cbar[gi_i]<-0.5))
            state_rows.append(rec)
        summ.append(dict(sample=s,K=K,tree=str(row[f"tree_K{K}"]),
                         w="/".join(f"{x:.2f}" for x in w),
                         n_genes=n,n_states=S,CMAX=CMAX_,
                         mean_post=round(float(post.max(1).mean()),3),
                         pct_post80=round(float((post.max(1)>=0.8).mean()),3),
                         wmin=round(float(w.min()),3),
                         snr_min=round(float(w.min()/np.median(sig)),2),
                         pct_unchanged=round(float(100*np.mean((Cmat[np.argmax(post,1)]==2).all(1))),1)))
        print(f"  {s} K={K} 基因 {n} 状态 {S} 后验中位 {np.median(post.max(1)):.3f}",flush=True)
    pd.DataFrame(prob_rows).to_csv(OUTP,index=False)
    pd.DataFrame(state_rows).to_csv(OUTS,index=False)
    M=pd.DataFrame(summ); M.to_csv(OUTM,index=False)
    print(f"\n写出 {OUTP} / {OUTS} / {OUTM}")
    print(f"平均后验 {M.mean_post.median():.3f}；后验>=0.8 占比 {M.pct_post80.median()*100:.0f}%")

if __name__=="__main__": main()
