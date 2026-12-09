#!/usr/bin/env python3
"""
反向验证 v2：先验外基因能否修正 w，修正后能否预测独立区段

审阅指出的问题（旧 89）
  - 只在【先验事件】内部按染色体分半 -> 没用到先验外基因
  - 打分用 max 而非对状态求和
  - 候选为空时 -1e300 导致整例被丢（26 例只保留 12 例，PT27 被丢）
  - K=3 用 CMAX=5，K=1/2 用 8，不可比

本版设计
  1. 基线 w_base ：只用【先验事件】拟合（就是现在主线做的事）
  2. 更新 w_upd  ：先验事件 + 【训练区段的先验外基因】
  3. 测试区段    ：另一批先验外基因（按染色体分半，与训练区段严格不重叠）
  4. 三组比较    ：w_base / w_upd / K=1(w=1)
     打分统一用【对状态求和的边际似然】，不是 max
     三组共用同一 CMAX(=8)、同一批观测、同一套失配处理
  5. 全部样本都保留，失败原因单独记一列

输出 data/panel27/w_update.csv
"""
import itertools, os, numpy as np, pandas as pd
from scipy.special import gammaln, logsumexp

CP="data/prior/combined_prior.csv"; RMAT="data/panel27/r_matrix_fixed.tsv"
RHO="data/panel27/rho_from_loh_baf.csv"; BAF="data/external/baf_sites_27.tsv"
OUT="data/panel27/w_update.csv"
SIG_FLOOR=0.08; MINCNT=2000; KAPPA=60.0; CMAX=8; WSTEP=0.10; WMIN=0.10
LAM_PRIOR=1.0; SIG_PRIOR=0.6; LAM_TREE=0.60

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
def str_tree(t):
    if isinstance(t,int): return f"c{t+1}"
    return f"({str_tree(t[0])},{str_tree(t[1])})"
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
def build_states(tree,CMAX_=CMAX):
    nodes,paths=node_paths(tree); nn=len(nodes); K=len(paths)
    best={}
    for dv in itertools.product(range(-2,CMAX_-2+1),repeat=nn):
        C=tuple(2+sum(dv[i] for i in paths[k]) for k in range(K))
        if any(c<0 or c>CMAX_ for c in C): continue
        nch=sum(1 for x in dv if x!=0)
        if C not in best or nch<best[C]: best[C]=nch
    st=sorted(best)
    return st, np.array([best[c] for c in st])

def prep(states,w,Rp):
    """预计算：每个状态的 Cbar、以及 (Cbar,H1) 唯一对与状态->对的映射"""
    Cmat=np.array(states); K=len(w)
    Cbar=Cmat@w
    Hs=[]
    for C in states:
        s={0.0}
        for k in range(K):
            contrib={round(w[k]*h,5) for h in range(0,C[k]+1)}
            s={round(a+b,5) for a in s for b in contrib}
        Hs.append(sorted(s))
    pairs=sorted({(round(Cbar[i],5),h) for i in range(len(states)) for h in Hs[i]})
    PA=np.array([p[0] for p in pairs]); PH=np.array([p[1] for p in pairs])
    idx={p:i for i,p in enumerate(pairs)}
    Hid=[np.array([idx[(round(Cbar[i],5),h)] for h in Hs[i]]) for i in range(len(states))]
    D=2*(1-Rp)+Rp*PA
    return Cbar,PA,PH,Hid,D

def log_emission(genes, gd, cbar, sig, gb, states, w, Rp, gmu, PREP=None):
    """返回 (n_genes, S) 的 log 发射（深度 + 该基因的 SNP BAF），对单倍型取 max"""
    if PREP is None: PREP=prep(states,w,Rp)
    Cbar,PA,PH,Hid,D=PREP
    S=len(states); n=len(genes)
    p1=((1-Rp)+Rp*PH)/D; p2=((1-Rp)+Rp*(PA-PH))/D
    ll=np.full((n,S),-1e300)
    for i,g in enumerate(genes):
        llcn=-0.5*((cbar[gd[g]]-Cbar)/sig[gd[g]])**2-np.log(sig[gd[g]])
        if g in gb.groups:
            sub=gb.get_group(g)
            alt=sub.alt.values.astype(int); nn_=sub.depth.values.astype(int)
            l1=bb(alt[:,None],nn_[:,None],p1[None,:]); l2=bb(alt[:,None],nn_[:,None],p2[None,:])
            Lb=np.sum(np.logaddexp(l1,l2)-np.log(2),axis=0)
        else:
            Lb=np.zeros(len(PA))
        ll[i]=llcn+np.array([Lb[Hid[j]].max() for j in range(S)])
    return ll

def fit_w(genes,gd,cbar,sig,gb,states,wgrid,Rp,gmu,nchg):
    best=(-np.inf,None)
    for w in wgrid:
        ll=log_emission(genes,gd,cbar,sig,gb,states,w,Rp,gmu)
        for i,g in enumerate(genes):
            mu=gmu.get(g,2.0); Cmat=np.array(states); Cbar=Cmat@w
            ll[i]-=0.5*LAM_PRIOR*((Cbar-mu)/SIG_PRIOR)**2 + LAM_TREE*nchg
        tot=float(logsumexp(ll,axis=1).sum())
        if tot>best[0]: best=(tot,w)
    return best

def predict(genes,gd,cbar,sig,gb,states,w,Rp,gmu,nchg):
    ll=log_emission(genes,gd,cbar,sig,gb,states,w,Rp,gmu)
    for i,g in enumerate(genes):
        mu=gmu.get(g,2.0); Cmat=np.array(states); Cbar=Cmat@w
        ll[i]-=0.5*LAM_PRIOR*((Cbar-mu)/SIG_PRIOR)**2 + LAM_TREE*nchg
    return float(logsumexp(ll,axis=1).sum())

def main():
    P=pd.read_csv(CP)
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    gmu={}; gprior={}
    for r in P.itertuples():
        et=str(r.etype); d_=1 if et in ("amp","gain") else (-1 if et in ("del","loss") else 0)
        mu=2.0+float(r.frac)*(float(r.cn)-2.0) if (np.isfinite(r.cn) and np.isfinite(r.frac)) else (2.0+d_*0.30 if d_!=0 else 2.0)
        for g in str(r.genes).split(";"):
            if g and g not in gmu: gmu[g]=mu; gprior[g]=1
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp):
            rows.append(dict(sample=s,status="无纯度")); continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        gb=B[B["sample"]==s].groupby("gene")
        prior_genes=[g for g in gd if g in gprior]
        nonprior=[g for g in gd if g not in gprior]
        if len(prior_genes)<3 or len(nonprior)<6:
            rows.append(dict(sample=s,status=f"基因太少 prior={len(prior_genes)} nonprior={len(nonprior)}")); continue
        # 先验外基因按染色体分训练/测试
        chmap={g:str(d.chr.values[gd[g]]) for g in nonprior}
        chrs=sorted(set(chmap.values()))
        if len(chrs)<2:
            rows.append(dict(sample=s,status="先验外基因只在一染色体")); continue
        tr_chr=set(chrs[0::2]); te_chr=set(chrs[1::2])
        tr=[g for g in nonprior if chmap[g] in tr_chr]
        te=[g for g in nonprior if chmap[g] in te_chr]
        if len(te)<4 or len(tr)<4:
            rows.append(dict(sample=s,status=f"训练/测试太少 {len(tr)}/{len(te)}")); continue
        rec=dict(sample=s,status="ok",rho=round(Rp,3),n_prior=len(prior_genes),
                 n_nonprior=len(nonprior),n_train=len(tr),n_test=len(te))
        trees2=list(trees(range(2))); WG2=comps(2)
        for K in (1,2,3):
            st,nch=build_states(list(trees(range(K)))[0]) if K>1 else build_states(0)
            if K==1:
                st,nch=build_states(0)
                wg=[(1.0,)]
            elif K==2: wg=WG2
            else: wg=comps(3)
            # 基线：只用先验基因
            if K==1:
                w_base=(1.0,)
            else:
                _,w_base=fit_w(prior_genes,gd,cbar,sig,gb,st,wg,Rp,gmu,nch)
            # 更新：先验 + 训练区段的先验外基因
            if K==1:
                w_upd=(1.0,)
            else:
                _,w_upd=fit_w(prior_genes+tr,gd,cbar,sig,gb,st,wg,Rp,gmu,nch)
            ll_base=predict(te,gd,cbar,sig,gb,st,w_base,Rp,gmu,nch) if w_base else -np.inf
            ll_upd =predict(te,gd,cbar,sig,gb,st,w_upd,Rp,gmu,nch)  if w_upd  else -np.inf
            rec[f"ll_K{K}_base"]=round(ll_base,1); rec[f"ll_K{K}_upd"]=round(ll_upd,1)
            rec[f"w_K{K}_base"]="/".join(f"{x:.2f}" for x in (w_base or [])) or "-"
            rec[f"w_K{K}_upd"] ="/".join(f"{x:.2f}" for x in (w_upd  or [])) or "-"
        rows.append(rec)
        print(f"  {s} ok  train={len(tr)} test={len(te)}  "
              f"K2 base={rec.get('ll_K2_base')} upd={rec.get('ll_K2_upd')}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    ok=T[T.status=="ok"]
    print(f"\n保留样本 {len(ok)}/{len(T)}（其余记了失败原因）")
    if len(ok):
        print("\n=== 在独立的先验外测试区段上")
        for K in (1,2,3):
            a=f"ll_K{K}_base"; b=f"ll_K{K}_upd"
            if a in ok and b in ok:
                print(f"  K={K}: base 中位 {ok[a].median():.1f}  upd 中位 {ok[b].median():.1f}  "
                      f"upd-base 中位 {(ok[b]-ok[a]).median():+.1f}")
        print(f"\n  K2_upd 比 K1_upd 好: {int((ok.ll_K2_upd>ok.ll_K1_upd).sum())}/{len(ok)}")
        print(f"  K3_upd 比 K2_upd 好: {int((ok.ll_K3_upd>ok.ll_K2_upd).sum())}/{len(ok)}")
        print(f"  K2_upd 比 K2_base 好: {int((ok.ll_K2_upd>ok.ll_K2_base).sum())}/{len(ok)}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
