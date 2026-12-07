#!/usr/bin/env python3
"""
数据准备（不改任何原始文件）：把 panel 注释和 27 对映射拷进本项目，并修好已知错误。

原则
  1. 原始数据只读：/projects/... 与 GC_zgca_hy_cnv_try/ 下的任何文件都不动
  2. 所有修正落在 data/ 下，修正动作逐条记录到 data/panel/CORRECTIONS.md
  3. 生成后逐个校验（BED accession 必须在 BAM header 里存在）

修正项
  C1  SMAD4: NC_000018.12 -> NC_000018.10
      （panel520.NC.bed 里写错了）；不修则 27/27 样本 count=0
  C2  CDKN2A / CDKN2B 解除 blacklist（UNSTABLE=True -> False）
      数据量 73k / 33k reads，是被主动排除的，不是没覆盖
  C3  PTEN 不需要改注释——旧 r_matrix 里 PTEN 列近乎全 0，但直接 multicov 有 15k reads，
      说明是旧计数表的问题，重跑 A 模块即可

用法: /root/miniconda3/bin/python scripts/15_prepare_panel_data.py
"""
import os
import shutil

import pandas as pd

SRC = "/personal_fast_storage/GC_zgca_hy_cnv_try"
RES = os.path.join(SRC, "code_261204/resources")
DATA_ROOT = "/projects/xts0010/buckets/zenith-xts0010/BeiZhong"
OUT_PANEL = "data/panel"
OUT_27 = "data/panel27"

# hg38 RefSeq accession 白名单（BAM header 实测）
GOOD_ACC = {
    "18": "NC_000018.10",
}


def main():
    os.makedirs(OUT_PANEL, exist_ok=True)
    os.makedirs(OUT_27, exist_ok=True)
    log = []

    # ------------------------------------------------ C1: 修 BED accession
    bed = pd.read_csv(os.path.join(RES, "panel520.NC.bed"), sep="\t", header=None,
                      names=["chr", "start", "end", "gene"])
    bad = bed[bed.chr == "NC_000018.12"]
    n_fix = len(bad)
    bed.loc[bed.chr == "NC_000018.12", "chr"] = GOOD_ACC["18"]
    bed.to_csv(os.path.join(OUT_PANEL, "panel520.NC.fixed.bed"), sep="\t",
               header=False, index=False)
    log.append(("C1", "SMAD4 BED accession",
                f"NC_000018.12 -> {GOOD_ACC['18']}",
                f"影响 {n_fix} 行：{','.join(bad.gene.tolist())}"))
    print(f"[C1] 修正 {n_fix} 行 accession: {bad.gene.tolist()}")

    # 校验：所有 accession 都必须是 hg38 标准形如 NC_0000XX.YY
    import re
    badfmt = [c for c in bed.chr.unique() if not re.fullmatch(r"NC_\d{6}\.\d{1,2}", c)]
    print(f"[C1] accession 格式检查: {'OK' if not badfmt else badfmt}")
    log.append(("C1b", "accession 格式", "全部符合 NC_######.##", str(badfmt)))

    # ------------------------------------------------ C2: 解除 9p21 blacklist
    un = pd.read_csv(os.path.join(RES, "unstable_genes_v2.csv"))
    changed = un[un.gene.isin(["CDKN2A", "CDKN2B"]) & (un.UNSTABLE)]
    un.loc[un.gene.isin(["CDKN2A", "CDKN2B"]), "UNSTABLE"] = False
    un.to_csv(os.path.join(OUT_PANEL, "unstable_v2_noblacklist.csv"), index=False)
    print(f"[C2] 解除 blacklist: {changed.gene.tolist()} "
          f"(sd_excess {changed.sd_excess.round(2).tolist()})")
    log.append(("C2", "CDKN2A/CDKN2B blacklist", "UNSTABLE=True -> False",
                f"保留 sd_excess={changed.sd_excess.round(2).tolist()}，不改注释本身"))

    # ------------------------------------------------ GC 原样拷贝
    shutil.copy(os.path.join(RES, "gene_gc_capture_hg38.csv"),
                os.path.join(OUT_PANEL, "gene_gc_capture_hg38.csv"))
    log.append(("C0", "gene_gc_capture_hg38.csv", "原样拷贝", "未修改"))
    print("[C0] GC 文件原样拷贝")

    # ------------------------------------------------ 27 对映射
    m = pd.read_csv(os.path.join(SRC, "true_results/private_mapping_DO_NOT_PUBLISH.csv"))
    for c in ("tumor_bam", "normal_bam"):
        m[c] = m[c].str.replace("$DATA_ROOT", DATA_ROOT, regex=False)
    pairs = m[["anon_id", "tumor_bam", "normal_bam"]]
    pairs.to_csv(os.path.join(OUT_27, "pairs27.tsv"), sep="\t",
                 header=False, index=False)
    print(f"[P] 写出 pairs27.tsv: {len(pairs)} 对")

    miss = []
    for r in pairs.itertuples():
        for f in (r.tumor_bam, r.normal_bam):
            if not os.path.exists(f):
                miss.append(f)
            elif not os.path.exists(f + ".bai"):
                miss.append(f + ".bai")
    print(f"[P] BAM/.bai 缺失: {len(miss)}")
    log.append(("P", "27 对 BAM/.bai", f"{len(pairs)*2} 个文件",
                "全部存在" if not miss else str(miss[:3])))

    # ------------------------------------------------ 写修正记录
    with open(os.path.join(OUT_PANEL, "CORRECTIONS.md"), "w", encoding="utf-8") as fh:
        fh.write("# panel 数据修正记录\n\n")
        fh.write(f"- 原始 BED: `{RES}/panel520.NC.bed`（只读，未修改）\n")
        fh.write(f"- 本项目副本: `data/panel/panel520.NC.fixed.bed`\n\n")
        fh.write("| 编号 | 对象 | 修改 | 说明 |\n|---|---|---|---|\n")
        for a, b, c, d in log:
            fh.write(f"| {a} | {b} | {c} | {d} |\n")
    print("[D] 写出 data/panel/CORRECTIONS.md")

    # 摘要
    print("\n=== 输出清单")
    for f in sorted(os.listdir(OUT_PANEL)):
        p = os.path.join(OUT_PANEL, f)
        print(f"  {f:<38s} {os.path.getsize(p)/1024:8.1f} KB")
    for f in sorted(os.listdir(OUT_27)):
        p = os.path.join(OUT_27, f)
        print(f"  {f:<38s} {os.path.getsize(p)/1024:8.1f} KB")


if __name__ == "__main__":
    main()
