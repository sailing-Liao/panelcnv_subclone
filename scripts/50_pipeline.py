#!/usr/bin/env python3
"""
端到端流水线：从仓库内输入一路跑到最终报告

步骤
----
 1  29  counts -> r_matrix
 2  27  ρ（BAF 的 LOH 区）
 3  28  每事件 BAF
 4  17  事件偏差
 5  18  等位状态
 6  42  K=1..4 扫描（子集和模型）
 7  43  建树（用 K=2）
 8  44  树约束的基因级分配 + 全基因组验证树朝向
 9  ——  汇总成一张最终报告

用法
  /root/miniconda3/bin/python scripts/50_pipeline.py            # 只补缺失的步骤
  /root/miniconda3/bin/python scripts/50_pipeline.py --force    # 全部重跑
输出
  data/panel27/final_report.csv
"""
import os, subprocess, sys, time
import numpy as np, pandas as pd

PY = sys.executable
STEPS = [
    ("29_build_r_matrix.py",  ["data/panel27/r_matrix_fixed.tsv"]),
    ("27_rho_from_baf.py",    ["data/panel27/rho_from_loh_baf.csv"]),
    ("28_baf_per_event.py",   ["data/panel27/baf_per_event.csv"]),
    ("17_subclone_ccf.py",    ["data/panel27/subclone_ccf.csv"]),
    ("18_baf_states.py",      ["data/panel27/baf_states.csv"]),
    ("69_combined_prior.py",  ["data/prior/combined_prior.csv"]),
    ("85_joint_v2.py",        ["data/panel27/joint_v2.csv"]),
    ("45_tree_k.py",          ["data/panel27/tree_k.csv"]),
    ("88_gene_hmm_v5.py",     ["data/panel27/gene_cn_prob_v5.csv",
                               "data/panel27/gene_state_v5.csv",
                               "data/panel27/gene_hmm_v5_summary.csv"]),
]
OUT = "data/panel27/final_report.csv"

def run_steps(force=False):
    for script, outputs in STEPS:
        if not force and all(os.path.exists(o) for o in outputs):
            print(f"  [skip] {script}  ({len(outputs)} 个输出齐全)")
            continue
        t0 = time.time()
        print(f"  [run ] {script} ...", flush=True)
        r = subprocess.run([PY, f"scripts/{script}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            print(f"  失败: {r.stderr.decode()[-500:]}")
            sys.exit(1)
        print(f"        完成 ({time.time()-t0:.1f}s)")

def build_report():
    rho = pd.read_csv("data/panel27/rho_from_loh_baf.csv").set_index("sample")
    ck  = pd.read_csv("data/panel27/joint_v2.csv").set_index("sample")
    gs  = pd.read_csv("data/panel27/gene_hmm_v5_summary.csv").set_index("sample")
    gprob = pd.read_csv("data/panel27/gene_cn_prob_v5.csv", usecols=["sample"])
    cp  = pd.read_csv("data/prior/combined_prior.csv")
    ev  = pd.read_csv("data/panel27/subclone_ccf.csv").drop_duplicates(["sample","event"])

    # 用「证据强度」决定 K，而不是简单取最大（否则 d32=0.5 也会选 K=3）
    #   d21 = test_K2 - test_K1 ; d32 = test_K3 - test_K2
    #   规则: d21 < -10 -> K=1 ; d32 > 10 -> K=3 ; 否则 K=2
    def pickK(r):
        d21 = float(r.test_K2 - r.test_K1)
        d32 = float(r.test_K3 - r.test_K2)
        if d21 < -10: return 1
        if d32 > 10:  return 3
        return 2
    def k_evidence(r):
        """K 的证据等级：strong = K=2 明显优于 K=1 且 K=3 不明显更好"""
        d21 = float(r.test_K2 - r.test_K1)
        d32 = float(r.test_K3 - r.test_K2)
        if d21 > 10 and abs(d32) < 10: return "strong"
        if d32 > 10 or d21 < -10:      return "strong"
        return "weak"
    kchoice   = {s: pickK(r)      for s, r in ck.iterrows()}
    kevidence = {s: k_evidence(r) for s, r in ck.iterrows()}

    rows = []
    for s in sorted(rho.index):
        rec = dict(sample=s, rho=round(float(rho.loc[s, "rho"]), 3)
                   if np.isfinite(rho.loc[s, "rho"]) else np.nan)
        if not np.isfinite(rec["rho"]):
            rec["status"] = "无纯度"
            rows.append(rec); continue
        if s not in ck.index:
            rec["status"] = "缺拟合结果"
            rows.append(rec); continue
        rec["K"] = kchoice[s]
        rec["K_evidence"] = kevidence[s]
        if s in ck.index:
            r=ck.loc[s]
            rec["tree"]=str(r[f"tree_K{rec['K']}"])
            rec["w"]=str(r[f"w_K{rec['K']}"])
            rec["n_events"]=int(r.n_events)
        # 三组分百分比（正常 / 各克隆，占全样本）
        wlist=[float(x) for x in str(rec.get("w","1.0")).split("/")]
        rec["normal_pct"]=round(100*(1-rec["rho"]),1)
        for k,wv in enumerate(wlist):
            rec[f"clone{k+1}_pct"]=round(100*rec["rho"]*wv,1)
        # 完整性：该样本必须真的有基因级结果
        has_gene = (gprob is not None) and (s in gprob["sample"].values)
        if not has_gene:
            rec["status"]="部分完成（缺基因级结果）"
            rows.append(rec); continue
        if s in gs.index:
            g=gs.loc[s]
            rec["gene_post_median"]=float(g.mean_post)
            rec["gene_pct_post80"]=round(100*float(g.pct_post80),1)
            rec["snr_min"]=float(g.snr_min)
            rec["minor_resolvable"]="是" if rec["snr_min"]>=1.0 else "否"
            rec["pct_unchanged"]=float(g.pct_unchanged)
        rec["status"] = "完成"
        rows.append(rec)
    T = pd.DataFrame(rows)
    T.to_csv(OUT, index=False)
    return T

def main():
    force = "--force" in sys.argv
    print("=== 50 端到端流水线")
    run_steps(force)
    print("\n=== 汇总")
    T = build_report()
    cols = [c for c in ["sample","status","rho","K","K_evidence","normal_pct","clone1_pct",
                        "clone2_pct","clone3_pct","tree","w","gene_post_median","snr_min"] if c in T]
    print(T[cols].to_string(index=False))
    print(f"\n完成 {int((T.status=='完成').sum())}/{len(T)}；写出 {OUT}")

if __name__ == "__main__":
    main()
