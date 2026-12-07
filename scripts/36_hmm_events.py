#!/usr/bin/env python3
"""事件级 HMM（按基因组距离加权），与基因级同一套逻辑。"""
import numpy as np, pandas as pd

CCF="data/panel27/subclone_ccf.csv"; PRIOR="data/prior/gastric_cnv_prior.csv"
PAIRS="data/prior/physical_pairs.csv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
BED="data/panel/panel520.NC.fixed.bed"
OUT="data/panel27/hmm_events.csv"; LCORR=100e6

def main(L=LCORR):
    bed=pd.read_csv(BED,sep="\t",header=None,names=["chr","start","end","gene"])
    bed["gene"]=bed.gene.str.strip()
    pos=bed.groupby("gene").agg(chr=("chr","first"),start=("start","first"))
    P=pd.read_csv(PRIOR); PA=pd.read_csv(PAIRS)
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    eg={r["event_id"]:str(r["panel_genes_on_event"]).split(";") for r in P.to_dict("records")}
    if "group_id" in PA.columns:
        for r in PA.to_dict("records"):
            eg[r["group_id"]]=str(r["on_panel"]).split(";"); dt[r["group_id"]]="del"
    C=pd.read_csv(CCF).drop_duplicates(["sample","event"])
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    rows=[]
    for s,d in C.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in ak.index: continue
        is_dual = (str(ak.loc[s,"model"])=="双克隆")
        w=min(max(float(ak.loc[s,"w"]),0.15),0.85) if is_dual else 1.0
        dev=d.dev.values; dl=np.array([1.0 if dt.get(e) in ("gain","amp") else -1.0 for e in d.event])
        g=(2**dev-1)*2.0/(Rp*dl)
        se=np.maximum(d.se.values*2*np.log(2)/Rp,0.15)
        cen=np.array([0.0,w,1-w,1.0]) if is_dual else np.array([0.0,1.0])
        E=np.exp(-0.5*((g[:,None]-cen[None,:])/se[:,None])**2)
        ch=[]; st=[]
        for e in d.event:
            gg=[x for x in eg.get(e,[]) if x in pos.index]
            if gg: ch.append(pos.loc[gg].chr.iloc[0]); st.append(int(pos.loc[gg].start.median()))
            else: ch.append("NA"); st.append(0)
        ch=np.array(ch); st=np.array(st)
        o=np.lexsort((st,ch)); g=g[o]; E=E[o]; ch=ch[o]; st=st[o]; ev=d.event.values[o]
        gap=np.full(len(g),np.inf)
        gap[1:]=np.where(ch[1:]==ch[:-1], np.maximum(st[1:]-st[:-1],1.0), np.inf)
        S=(4 if is_dual else 2); n=len(g)
        a=np.zeros((n,S)); a[0]=E[0]/max(E[0].sum(),1e-300)
        for t in range(1,n):
            eps=1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0
            eps=min(max(eps,0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            u=E[t]*(a[t-1]@T); a[t]=u/max(u.sum(),1e-300)
        b=np.zeros((n,S)); b[-1]=1.0
        for t in range(n-2,-1,-1):
            eps=1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0
            eps=min(max(eps,0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            v=T@(E[t+1]*b[t+1]); b[t]=v/max(v.sum(),1e-300)
        post=a*b; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        mk=post.argmax(1)
        for i in range(n):
            rows.append(dict(sample=s,event=ev[i],chr=ch[i],start=int(st[i]),
                             g=round(float(g[i]),3),se=round(float(se[i]),3),w=round(w,3),
                             hmm_lab=(["absent","cloneA","cloneB","trunk"] if is_dual else ["absent","present"])[mk[i]],
                             hmm_post=round(float(post[i,mk[i]]),3),
                             gap_prev=round(float(gap[i]/1e6),1) if np.isfinite(gap[i]) else np.nan))
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    ind=pd.read_csv(AK).set_index("sample")
    print(T.groupby("sample").agg(n=("event","size"),post=("hmm_post","mean")).round(3).to_string())
    print(f"\n平均后验 {T.hmm_post.mean():.3f}；后验>0.8 占 {np.mean(T.hmm_post>0.8)*100:.0f}%")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
