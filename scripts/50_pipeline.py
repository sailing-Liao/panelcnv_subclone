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
    ("29_build_r_matrix.py", "data/panel27/r_matrix_fixed.tsv"),
    ("27_rho_from_baf.py",   "data/panel27/rho_from_loh_baf.csv"),
    ("28_baf_per_event.py",  "data/panel27/baf_per_event.csv"),
    ("17_subclone_ccf.py",   "data/panel27/subclone_ccf.csv"),
    ("18_baf_states.py",     "data/panel27/baf_states.csv"),
    ("42_k_sweep.py",        "data/panel27/k_sweep.csv"),
    ("43_tree_subsets.py",   "data/panel27/tree_fit.csv"),
    ("44_tree_constrained.py","data/panel27/tree_orientation.csv"),
    ("45_tree_k.py",          "data/panel27/tree_k.csv"),
    ("46_gene_hmm_tree.py",   "data/panel27/gene_cn_tree.csv"),
]
OUT = "data/panel27/final_report.csv"

def run_steps(force=False):
    for script, sentinel in STEPS:
        if not force and os.path.exists(sentinel):
            print(f"  [skip] {script}  ({sentinel} 已存在)")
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
    kw  = pd.read_csv("data/panel27/k_sweep.csv")
    tr  = pd.read_csv("data/panel27/tree_fit.csv")
    to  = pd.read_csv("data/panel27/tree_orientation.csv")
    tk  = pd.read_csv("data/panel27/tree_k.csv")
    gs  = pd.read_csv("data/panel27/gene_cn_tree_summary.csv")
    ev  = pd.read_csv("data/panel27/subclone_ccf.csv").drop_duplicates(["sample","event"])

    # 选 K：优先 K=3（无小克隆且 R² 明显更高），否则 K=2
    kchoice = {}
    for s, x in tk.groupby("sample"):
        x = x.sort_values("K")
        ok3 = x[(x.K == 3) & (x.tiny == 0)]
        if len(ok3):
            r2_2 = float(x[x.K == 2].R2.iloc[0]) if len(x[x.K == 2]) else -9
            r2_3 = float(ok3.R2.max())
            kchoice[s] = 3 if (r2_3 - r2_2) >= 0.05 else 2
        else:
            kchoice[s] = 2

    rows = []
    for s in sorted(rho.index):
        rec = dict(sample=s, rho=round(float(rho.loc[s, "rho"]), 3)
                   if np.isfinite(rho.loc[s, "rho"]) else np.nan)
        if not np.isfinite(rec["rho"]):
            rec["status"] = "无纯度"
            rows.append(rec); continue
        rec["K"] = kchoice.get(s, 1)
        x = tk[(tk["sample"] == s) & (tk.K == rec["K"])]
        if len(x):
            rec["fit_R2"] = float(x.R2.iloc[0])
            rec["fit_rmse"] = float(x.rmse.iloc[0])
            rec["tree"] = str(x.tree.iloc[0])
            rec["w"] = str(x.w.iloc[0])
        o = to[to["sample"] == s]
        if len(o):
            rec["orientation_genome"] = o.prefer.iloc[0]
            rec["orientation_prior"] = o.prior_impl.iloc[0]
            rec["orientation_gain"] = float(o.gain.iloc[0])
            rec["orientation_agree"] = ("是" if o.prefer.iloc[0] == o.prior_impl.iloc[0]
                                        else ("—" if o.prior_impl.iloc[0] == "?" else "否"))
        gsum = gs[gs["sample"] == s]
        if len(gsum):
            rec["gene_post_median"] = float(gsum.mean_post.iloc[0])
            rec["gene_pct_post80"] = round(100*float(gsum.pct_post80.iloc[0]), 1)
            rec["wmin"] = float(gsum.wmin.iloc[0])
            rec["snr_min"] = float(gsum.snr_min.iloc[0])
            rec["minor_resolvable"] = "是" if rec["snr_min"] >= 1.0 else "否"
            rec["pct_unchanged"] = float(gsum.pct_unchanged.iloc[0])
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
    cols = [c for c in ["sample","status","rho","K","tree","w","normal_pct",
                        "clone1_pct","clone2_pct","clone3_pct",
                        "gene_post_median","gene_pct_post80","snr_min","minor_resolvable"] if c in T]
    print(T[cols].to_string(index=False))
    print(f"\n完成 {int((T.status=='完成').sum())}/{len(T)}；写出 {OUT}")

if __name__ == "__main__":
    main()
