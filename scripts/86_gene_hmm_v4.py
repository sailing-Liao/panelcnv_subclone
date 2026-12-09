#!/usr/bin/env python3
"""
基因级 HMM v4：与 85 共用状态生成 + 接入逐 SNP BAF

与 46 的区别
  46: 状态 = (clade, delta)，只允许"一个 clade 一次改变"，发射只用深度，CN 上限 4
  86: 状态 = 树节点 delta 组合 -> 克隆 CN 向量（与 85 同一套生成）
      发射 = 深度（每个基因）+ 逐 SNP BAF（每个位点，未定相 50/50）
      CN 上限与 85 一致

输出
  data/panel27/gene_cn_prob_v4.csv   每基因每克隆 P(CN=0..CMAX)
  data/panel27/gene_cn_v4.csv        MAP 的克隆 CN
  data/panel27/gene_hmm_v4_summary.csv
"""
import itertools, numpy as np, pandas as pd
from scipy.special import gammaln

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
JT="data/panel27/joint_v2.csv"
OUTP="data/panel27/gene_cn_prob_v4.csv"; OUTC="data/panel27/gene_cn_v4.csv"
OUTS="data/panel27/gene_hmm_v4_summary.csv"
SIG_FLOOR=0.08; MINCNT=2000; KAPPA=60.0; CMAX=6
L_MB=100.0; P_FLOOR=0.03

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
    """把 '((c1,c2),c3)' 解析回嵌套 tuple"""
    i=0
    def parse():
        nonlocal i
        if s[i]=='(':
            i+=1; a=parse(); i+=1  # skip ','
            b=parse(); i+=1        # skip ')'
            return (a,b)
        j=i
        while i<len(s) and s[i]!=')' and s[i]!=',': i+=1
        tok=s[j:i].strip().lstrip('c')
        return int(tok)-1
    return parse()
def bb(a_,n_,p,kappa=KAPPA):
    p=np.clip(p,1e-6,1-1e-6); al=p*kappa; be=(1-p)*kappa
    return (gammaln(n_+1)-gammaln(a_+1)-gammaln(n_-a_+1)
            +gammaln(a_+al)-gammaln(al)+gammaln(n_-a_+be)-gammaln(be)
            -gammaln(n_+al+be)+gammaln(al+be))

def baf_ll(alt,n,h1,w,Rp):
    """给定单倍型分配 h1，逐 SNP 混合（未定相）"""
    if n.size==0: return 0.0
    H1=float(np.dot(w,h1)); Cbar=float(np.dot(w,[c for c in h1]))  # 占位
    return None

def build_states(tree,CMAX_):
    """枚举树节点 delta -> 可达的克隆 CN 向量（去重）"""
    nodes,paths=node_paths(tree); nn=len(nodes); K=len(paths)
    out=set()
    for dv in itertools.product(range(-2,CMAX_-2+1),repeat=nn):
        C=tuple(2+sum(dv[i] for i in paths[k]) for k in range(K))
        if any(c<0 or c>CMAX_ for c in C): continue
        out.add(C)
    return sorted(out)

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    JTd=pd.read_csv(JT).set_index("sample")
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    # 每个 SNP 归给第一个包含它的基因所在事件
    gene2ev={}
    for i,r in enumerate(P.itertuples()):
        for g in str(r.genes).split(";"):
            if g and g not in gene2ev: gene2ev[g]=i
    prob_rows=[]; cn_rows=[]; summ=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in JTd.index: continue
        row=JTd.loc[s]
        d21=float(row.test_K2-row.test_K1); d32=float(row.test_K3-row.test_K2)
        K = 1 if d21<-10 else (3 if d32>10 else 2)
        tree=parse_tree(str(row[f"tree_K{K}"]))
        w=np.array([float(x) for x in str(row[f"w_K{K}"]).split("/")])
        states=build_states(tree,CMAX)
        S=len(states)
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s]; bs=bs[bs.gene.isin(gd)]
        bs["evid"]=bs.gene.map(gene2ev)
        # 基因只归给第一个包含它的事件（避免重叠事件重复输出）
        seen=set(); evs=[]
        for i,r in enumerate(P.itertuples()):
            gs=[x for x in str(r.genes).split(";") if x in gd and x not in seen]
            if not gs: continue
            seen.update(gs)
            idx=[gd[x] for x in gs]
            sub=bs[bs.evid==i]
            pos=float(np.mean(d.start.values[idx]))
            chr_=str(d.chr.values[idx[0]])
            evs.append(dict(i=i,idx=idx,cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                            alt=sub.alt.values.astype(int),n=sub.depth.values.astype(int),
                            chr=chr_,pos=pos))
        if len(evs)<5: continue
        evs.sort(key=lambda e:(e["chr"],e["pos"]))
        # 发射矩阵 (n_events x S)
        E=np.full((len(evs),S),-1e300)
        for ei,e in enumerate(evs):
            for si,C in enumerate(states):
                Cbar=float(np.dot(w,C))
                ll=-0.5*((e["cn"]-Cbar)/e["sig"])**2-np.log(e["sig"])
                D=2*(1-Rp)+Rp*Cbar
                best=-np.inf
                for h1 in itertools.product(*[range(0,c+1) for c in C]):
                    H1=float(np.dot(w,h1))
                    p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cbar-H1))/D
                    if e["n"].size:
                        l1=bb(e["alt"],e["n"],p1); l2=bb(e["alt"],e["n"],p2)
                        lb=float(np.sum(np.logaddexp(l1,l2)-np.log(2)))
                    else: lb=0.0
                    if ll+lb>best: best=ll+lb
                E[ei,si]=best
        # 距离加权 HMM
        gaps=np.full(len(evs),np.inf)
        for t in range(1,len(evs)):
            if evs[t]["chr"]==evs[t-1]["chr"]:
                gaps[t]=max(evs[t]["pos"]-evs[t-1]["pos"],1.0)
        A=np.zeros((len(evs),S)); A[0]=np.exp(E[0]-E[0].max()); A[0]/=A[0].sum()
        for t in range(1,len(evs)):
            e_=min(max(max(1-np.exp(-gaps[t]/(L_MB*1e6)) if np.isfinite(gaps[t]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e_)*np.eye(S)+e_*np.full((S,S),1.0/S)
            v=(A[t-1]@T)*np.exp(E[t]-E[t].max()); A[t]=v/max(v.sum(),1e-300)
        Bm=np.zeros((len(evs),S)); Bm[-1]=1.0
        for t in range(len(evs)-2,-1,-1):
            e_=min(max(max(1-np.exp(-gaps[t+1]/(L_MB*1e6)) if np.isfinite(gaps[t+1]) else 1.0,P_FLOOR),0),0.999)
            T=(1-e_)*np.eye(S)+e_*np.full((S,S),1.0/S)
            v=T@(np.exp(E[t+1]-E[t+1].max())*Bm[t+1]); Bm[t]=v/max(v.sum(),1e-300)
        post=A*Bm; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        # 逐基因输出
        for ei,e in enumerate(evs):
            for gi in e["idx"]:
                g=d.gene.values[gi]
                over = cbar[gi] > CMAX+0.5
                for k in range(K):
                    pr=np.zeros(CMAX+1)
                    for si,C in enumerate(states): pr[C[k]]+=post[ei,si]
                    r_=dict(sample=s,gene=g,clone=k+1,w=round(float(w[k]),2),
                            cbar=round(float(cbar[gi]),2),
                            K=K,tree=str(row[f"tree_K{K}"]),
                            event_id=P.event_id.values[e["i"]],
                            over_CN_range=int(over))
                    for c in range(CMAX+1): r_[f"P_CN{c}"]=(np.nan if over else round(float(pr[c]),3))
                    r_["mean_CN"]=(np.nan if over else round(float((pr*np.arange(CMAX+1)).sum()),2))
                    prob_rows.append(r_)
                mj=int(np.argmax(post[ei]))
                Cm=states[mj]
                cn_rows.append(dict(sample=s,gene=g,chr=d.chr.values[gi],start=int(d.start.values[gi]),
                                    cbar=round(float(cbar[gi]),3),sig=round(float(sig[gi]),3),
                                    event_id=P.event_id.values[e["i"]],K=K,
                                    **{f"C{k+1}":(np.nan if over else Cm[k]) for k in range(K)},
                                    post=round(float(post[ei,mj]),3),
                                    over_CN_range=int(over)))
        # 事件外的基因：所有克隆 CN=2（P(CN=2)=1）
        covered=set()
        for e in evs: covered.update(d.gene.values[e["idx"]])
        for gi,g in enumerate(d.gene.values):
            if g in covered: continue
            for k in range(K):
                r_=dict(sample=s,gene=g,clone=k+1,w=round(float(w[k]),2),
                        cbar=round(float(cbar[gi]),2),K=K,tree=str(row[f"tree_K{K}"]),
                        event_id="(无事件)",over_CN_range=0)
                for c in range(CMAX+1): r_[f"P_CN{c}"]=(1.0 if c==2 else 0.0)
                r_["mean_CN"]=2.0
                prob_rows.append(r_)
            cn_rows.append(dict(sample=s,gene=g,chr=d.chr.values[gi],start=int(d.start.values[gi]),
                                cbar=round(float(cbar[gi]),3),sig=round(float(sig[gi]),3),
                                event_id="(无事件)",K=K,
                                **{f"C{k+1}":2 for k in range(K)},post=1.0,over_CN_range=0))
        mj=np.array([np.argmax(post[t]) for t in range(len(evs))])
        # 与 46 对齐的汇总字段
        unch=float(np.mean([all(states[mj[t]][k]==2 for k in range(K)) for t in range(len(evs))]))
        summ.append(dict(sample=s,K=K,tree=str(row[f"tree_K{K}"]),
                         w="/".join(f"{x:.2f}" for x in w),
                         n_events=len(evs),n_states=S,
                         mean_post=round(float(np.mean([post[t,mj[t]] for t in range(len(evs))])),3),
                         pct_post80=round(float(np.mean([post[t,mj[t]]>=0.8 for t in range(len(evs))])),3),
                         wmin=round(float(w.min()),3),
                         snr_min=round(float(w.min()/np.median(sig)),2),
                         pct_unchanged=round(100*unch,1)))
        print(f"  {s}  K={K}  状态数 {S}  事件 {len(evs)}  "
              f"后验中位 {np.median([post[t,mj[t]] for t in range(len(evs))]):.3f}",flush=True)
    pd.DataFrame(prob_rows).to_csv(OUTP,index=False)
    pd.DataFrame(cn_rows).to_csv(OUTC,index=False)
    S_=pd.DataFrame(summ); S_.to_csv(OUTS,index=False)
    print(f"\n写出 {OUTP} / {OUTC} / {OUTS}")
    print(f"平均后验 {S_.mean_post.median():.3f}；后验>=0.8 占比 {S_.pct_post80.median()*100:.0f}%")

if __name__=="__main__": main()
