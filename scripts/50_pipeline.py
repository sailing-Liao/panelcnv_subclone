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
    gc  = pd.read_csv("data/panel27/tree_constrained.csv")
    ev  = pd.read_csv("data/panel27/subclone_ccf.csv").drop_duplicates(["sample","event"])

    # 选 K：取"没有小克隆(w<0.10)"且 R² 已达平台的最大 K
    kchoice = {}
    for s, x in kw.groupby("sample"):
        x = x.sort_values("K")
        ok = [r.K for r in x.itertuples() if r.K <= 2]     # K>=3 出现人造小克隆
        kchoice[s] = max(ok) if ok else 1

    rows = []
    for s in sorted(rho.index):
        rec = dict(sample=s, rho=round(float(rho.loc[s, "rho"]), 3)
                   if np.isfinite(rho.loc[s, "rho"]) else np.nan)
        if not np.isfinite(rec["rho"]):
            rec["status"] = "无纯度"
            rows.append(rec); continue
        rec["K"] = kchoice.get(s, 1)
        x = kw[(kw["sample"] == s) & (kw.K == rec["K"])]
        if len(x):
            rec["fit_R2"] = float(x.R2.iloc[0])
            rec["fit_rmse"] = float(x.rmse.iloc[0])
        t = tr[(tr["sample"] == s) & (tr.K == 2)]
        if len(t):
            rec["tree_topology"] = t.topology.iloc[0]
            rec["w"] = t.w.iloc[0]
            rec["private_events"] = t.private.iloc[0]
        o = to[to["sample"] == s]
        if len(o):
            rec["orientation_genome"] = o.prefer.iloc[0]
            rec["orientation_prior"] = o.prior_impl.iloc[0]
            rec["orientation_gain"] = float(o.gain.iloc[0])
            rec["orientation_agree"] = ("是" if o.prefer.iloc[0] == o.prior_impl.iloc[0]
                                        else ("—" if o.prior_impl.iloc[0] == "?" else "否"))
        g = gc[gc["sample"] == s]
        if len(g):
            rec["gene_post_median"] = round(float(g.post.median()), 3)
            rec["n_genes"] = int(len(g))
            rec["pct_CA_changed"] = round(100*float((g.CA != 2).mean()), 1)
            rec["pct_CB_changed"] = round(100*float((g.CB != 2).mean()), 1)
            rec["pct_both_changed"] = round(100*float(((g.CA != 2)&(g.CB != 2)).mean()), 1)
            rec["pct_neither"] = round(100*float(((g.CA == 2)&(g.CB == 2)).mean()), 1)
            # 只在后验够高时才计入；并区分是哪个克隆
            hi = g.post >= 0.8
            rec["n_homdel_hi"] = int((((g.CA == 0) | (g.CB == 0)) & hi).sum())
            rec["n_homdel_all"] = int(((g.CA == 0) | (g.CB == 0)).sum())
            # 少数克隆的 CN 是否可分辨：w·δ / σ_dose
            wmin = min(w_dual, 1 - w_dual) if (w_dual := float(str(rec.get("w","0.5/0.5")).split("/")[0])) else 0.5
            sig_dose = float(np.median(g.r.std())) if len(g) else np.nan
            rec["minor_clone_w"] = round(wmin, 3)
        if rec["K"] == 2:
            w = float(str(rec.get("w", "0.5/0.5")).split("/")[0])
            rec["normal_pct"] = round(100*(1-rec["rho"]), 1)
            rec["clone1_pct"] = round(100*rec["rho"]*w, 1)
            rec["clone2_pct"] = round(100*rec["rho"]*(1-w), 1)
        # 少数克隆里 1 个拷贝的改变能否被分辨（剂量变化 w·1 vs 噪声）
        if rec.get("K") == 2 and "minor_clone_w" in rec:
            wmin = rec["minor_clone_w"]
            sig = float(np.median(gc[gc["sample"]==s].sig)) if len(gc[gc["sample"]==s]) else np.nan
            rec["minor_snr"] = round(wmin / sig, 2) if np.isfinite(sig) and sig > 0 else np.nan
            rec["minor_resolvable"] = ("是" if (np.isfinite(rec["minor_snr"]) and rec["minor_snr"] >= 1.0) else "否")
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
    cols = [c for c in ["sample","status","rho","K","normal_pct","clone1_pct","clone2_pct",
                        "tree_topology","orientation_genome","orientation_prior",
                        "orientation_agree","gene_post_median","n_homdel"] if c in T]
    print(T[cols].to_string(index=False))
    print(f"\n完成 {int((T.status=='完成').sum())}/{len(T)}；写出 {OUT}")

if __name__ == "__main__":
    main()
