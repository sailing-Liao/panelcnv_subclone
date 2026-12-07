#!/usr/bin/env python3
"""
counts.tsv -> r_matrix_fixed.tsv（调用 vendor/A2_normalize.py）

这一步把「每基因的 T/N read 计数」变成「相对剂量 r」：
  1. nrm = count / 该样本 panel 总 reads
  2. r_pair_norm = log2(nrm_T / nrm_N)
  3. 中位数中心化 -> GC 12 箱校正 -> 再中心化
  4. 打 flag（low_count / no_gc / extreme_gc / unstable / ok）

输入（全部在本目录内）
  data/panel27/counts/counts.tsv            multicov 原始计数
  data/panel27/counts/bam_order.tsv         T/N 列对应关系
  data/panel/panel520.NC.fixed.bed         修正后的 panel
  data/panel/gene_gc_capture_hg38.csv       每基因捕获 GC
  data/panel/unstable_v2_noblacklist.csv    不稳定基因

输出
  data/panel27/r_matrix_fixed.tsv

用法: /root/miniconda3/bin/python scripts/29_build_r_matrix.py
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NORM = os.path.join(HERE, "vendor", "A2_normalize.py")
OUT  = "data/panel27/r_matrix_fixed.tsv"

ARGS = ["--counts",   "data/panel27/counts/counts.tsv",
        "--order",    "data/panel27/counts/bam_order.tsv",
        "--panel",    "data/panel/panel520.NC.fixed.bed",
        "--gc",       "data/panel/gene_gc_capture_hg38.csv",
        "--unstable", "data/panel/unstable_v2_noblacklist.csv",
        "--out",      OUT]


def main():
    # 只检查真正的输入（--out 的路径允许尚不存在）
    flags = ARGS[0::2]; vals = ARGS[1::2]
    for f, a in zip(flags, vals):
        if f == "--out":
            continue
        if not os.path.exists(a):
            sys.exit(f"缺输入: {a}")
    cmd = [sys.executable, NORM] + ARGS
    print("运行:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"归一化失败，退出码 {r.returncode}")
    import pandas as pd
    d = pd.read_csv(OUT, sep="\t")
    print(f"写出 {OUT}  {d.shape[0]} 行 × {d.shape[1]} 列；"
          f"flag=ok 占 {(d.flag=='ok').mean()*100:.1f}%")


if __name__ == "__main__":
    main()
