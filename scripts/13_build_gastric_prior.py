#!/usr/bin/env python3
"""
构建胃癌 CNV 先验表（gene / locus / arm 三级 + 配对关系）。

坐标从 panel520.chr.bed 取（gene body，hg38），保证"先验表里的基因"和
"我们能测到的基因"是同一套坐标。

用法: /root/miniconda3/bin/python scripts/13_build_gastric_prior.py
"""
import json
import os

import pandas as pd

BED = "/personal_fast_storage/GC_zgca_hy_cnv_try/code_261204/resources/panel520.chr.bed"
OUT_CSV = "data/prior/gastric_cnv_prior.csv"
OUT_META = "data/prior/gastric_cnv_prior_meta.json"

# ---------------------------------------------------------------- 事件定义
# (id, 区域, 基因, 类型, 粒度, 亚型, 频率区间, 证据级, 证据类型, 配对类型,
#  共现, 互斥, 说明, 来源key)
E = [
    # ---------------- 扩增：有药/有指南
    ("AMP_ERBB2", "17q12", "ERBB2", "amp", "locus", "all",
     "4.3-14.9%", "A", "IHC/FISH+NGS+III期试验", "physical",
     "", "", "胃癌最重要的可药靶点；ToGA 试验确立曲妥珠单抗。17q12 扩增子通常同时含 GRB7/MIEN1/PGAP3（物理共扩增，不是生物学协同）",
     "realworld_kr"),
    ("AMP_MET", "7q31.2", "MET", "amp", "locus", "all",
     "3.5-4.5%", "A", "NGS+FISH", "none", "", "AMP_ERBB2",
     "MET 扩增是 EGFR-TKI 耐药机制之一；与 ERBB2 扩增倾向于不同病例（互斥）", "realworld_kr"),
    ("AMP_FGFR2", "10q26", "FGFR2", "amp", "locus", "all",
     "5.1%", "B", "NGS+队列", "none", "", "",
     "FGFR2 扩增/融合；FGFR 抑制剂在研。多篇报告与弥漫型相关", "realworld_kr"),
    ("AMP_EGFR", "7p11.2", "EGFR", "amp", "locus", "all",
     "3-5%", "B", "NGS", "none", "ARM_7p", "",
     "EGFR 扩增在胃癌少于肺癌；常与 7p 臂级获得一起出现", "cgh_gc"),
    ("AMP_KRAS", "12p12.1", "KRAS", "amp", "locus", "all",
     "3-6%", "C", "NGS", "none", "", "",
     "以突变为主，扩增少见", "literature"),
    ("AMP_CCND1", "11q13.3", "CCND1,FGF3,FGF4,FGF19", "amp", "locus", "all",
     "5-10%", "B", "NGS+CGH", "physical", "", "",
     "11q13 扩增子同时含 CCND1 和 FGF3/4/19——物理共扩增；FGFR 抑制剂试验常看这里", "cgh_gc"),
    ("AMP_CCNE1", "19q12", "CCNE1", "amp", "locus", "AFPGC",
     "AFPGC 中显著富集", "B", "WES+PDX", "statistical", "AMP_ERBB2", "",
     "AFPGC（甲胎蛋白胃癌）预后差；CCNE1 与 ERBB2 扩增可同时出现，且各自独立预后不良", "afpgc"),
    ("AMP_MYC", "8q24.21", "MYC", "amp", "locus", "all",
     "10-20%", "B", "CGH+WES", "statistical", "ARM_8q", "",
     "常伴随整条 8q 获得；AFPGC 中 8q24.21 扩增提示预后更差", "afpgc"),
    ("AMP_MDM2", "12q15", "MDM2,CDK4", "amp", "locus", "all",
     "2-5%", "C", "CGH", "physical", "", "",
     "12q14-15 扩增子含 MDM2 与 CDK4；胃癌中少见，脂肪肉瘤更典型", "cgh_gc"),
    ("AMP_9p24", "9p24.1", "JAK2,CD274,PDCD1LG2", "amp", "locus", "EBV",
     "EBV 亚型 ~15%", "B", "WES+表达", "physical", "", "",
     "EBV 阳性胃癌特征性扩增；同一扩增子含 JAK2 + PD-L1 + PD-L2（物理共扩增），是 PD-1 疗效的候选标志", "ebv"),
    ("AMP_SOX2", "3q26.33", "SOX2", "amp", "locus", "all",
     "5-10%", "C", "CGH", "statistical", "ARM_3q", "",
     "3q 扩增子上的常见靶点；与鳞样分化相关", "cgh_gc"),
    ("AMP_PIK3CA", "3q26.32", "PIK3CA", "amp", "locus", "all",
     "少见", "C", "NGS", "statistical", "ARM_3q", "",
     "以激活突变为主，扩增少", "literature"),
    ("AMP_VEGFA", "6p21.1", "VEGFA", "amp", "locus", "EAC",
     "EAC 10-20%", "C", "NGS", "none", "", "",
     "食管腺癌更典型；胃癌数据较少", "molec_path"),

    # ---------------- 缺失：9p21 一组
    ("DEL_CDKN2A", "9p21.3", "CDKN2A", "del", "locus", "all",
     "纯合 10.7-19%", "A", "FISH+IHC+WES", "physical", "DEL_CDKN2B,DEL_MTAP", "",
     "9p21.3 共缺失的核心；纯合缺失是 IDH 突变星形细胞瘤分级依据，也是胃癌常见事件", "9p21_tma"),
    ("DEL_CDKN2B", "9p21.3", "CDKN2B", "del", "locus", "all",
     "随 CDKN2A", "A", "FISH", "physical", "DEL_CDKN2A", "",
     "与 CDKN2A 相距 ~35 kb，几乎总是同进同退", "9p21_tma"),
    ("DEL_MTAP", "9p21.3", "MTAP", "del", "locus", "all",
     "10.3%", "A", "IHC+FISH", "physical", "DEL_CDKN2A", "",
     "约 80-90% 的 9p21.3 纯合缺失同时含 MTAP 与 CDKN2A；MTAP 缺失 → PRMT5 抑制剂试验", "mtap_gastric"),

    # ---------------- 缺失：其他
    ("DEL_TP53", "17p13.1", "TP53", "del", "locus", "all",
     "LOH 高频", "A", "CGH+NGS", "statistical", "ARM_17p", "",
     "17p LOH 是胃癌最常见的缺失之一；常伴随 TP53 突变", "cgh_gc"),
    ("DEL_SMAD4", "18q21.2", "SMAD4", "del", "locus", "all",
     "20-30%", "B", "CGH+NGS", "statistical", "ARM_18q", "",
     "18q 缺失的核心；肠型更常见", "cgh_gc"),
    ("DEL_RB1", "13q14.2", "RB1", "del", "locus", "all",
     "10-20%", "B", "CGH", "statistical", "ARM_13q", "",
     "常与 13q 臂级缺失一起", "cgh_gc"),
    ("DEL_PTEN", "10q23.31", "PTEN", "del", "locus", "all",
     "10-20%", "B", "CGH+NGS", "statistical", "", "",
     "10q 缺失的核心；PIK3CA 突变与 PTEN 缺失互相富集", "cgh_gc"),
    ("DEL_ARID1A", "1p36.11", "ARID1A", "del", "locus", "all",
     "CNV 较少", "B", "WES", "none", "", "",
     "以截短突变/甲基化为主，CNV 不是主要机制——不要把它当缺失先验", "tcga_stad"),
    ("DEL_ATM", "11q22.3", "ATM", "del", "locus", "all",
     "10-20%", "C", "NGS", "none", "", "",
     "11q 缺失的一部分；与 HRD 相关", "literature"),
    ("DEL_CDH1", "16q22.1", "CDH1", "del", "locus", "diffuse",
     "少见", "B", "WES", "none", "", "",
     "弥漫型胃癌以 CDH1 突变/启动子甲基化为主，CNV 少见", "tcga_stad"),
    ("DEL_BRCA2", "13q13.1", "BRCA2", "del", "locus", "all",
     "少见", "C", "NGS", "statistical", "ARM_13q", "",
     "HRD 相关；常随 13q 臂级缺失", "literature"),

    # ---------------- 臂级获得
    ("ARM_1q", "1q", "", "gain", "arm", "CIN", "常见", "C", "CGH+WES", "statistical", "ARM_8q,ARM_20q", "", "CIN 型胃癌常见臂级获得", "cin_gc"),
    ("ARM_3q", "3q", "", "gain", "arm", "CIN", "常见", "C", "CGH+WES", "statistical", "AMP_SOX2,AMP_PIK3CA", "", "含 SOX2 / PIK3CA 位点；3q26 扩增子是常见靶区", "cin_gc"),
    ("ARM_5p", "5p", "", "gain", "arm", "CIN", "常见", "C", "CGH", "statistical", "", "", "", "cin_gc"),
    ("ARM_7p", "7p", "", "gain", "arm", "CIN", "常见", "C", "CGH+WES", "statistical", "ARM_8q", "", "含 EGFR 位点", "cin_gc"),
    ("ARM_7q", "7q", "", "gain", "arm", "CIN", "常见", "C", "CGH+WES", "statistical", "ARM_7p", "", "含 MET 位点", "cin_gc"),
    ("ARM_8q", "8q", "", "gain", "arm", "CIN", "最常见", "B", "CGH+WES", "statistical", "ARM_20q,ARM_7p", "", "CIN 型最突出的臂级获得；含 MYC", "cin_gc"),
    ("ARM_13q", "13q", "", "loss", "arm", "all", "常见", "B", "CGH+WES", "statistical", "DEL_RB1,DEL_BRCA2", "", "含 RB1/BRCA2；文献里 13q 两个方向都报过，这里按'缺失'记（与 RB1 一致）", "cgh_gc"),
    ("ARM_20q", "20q", "", "gain", "arm", "CIN", "常见", "B", "CGH+WES", "statistical", "ARM_8q,ARM_20p", "", "与 8q 一起构成 CIN 型的标志性模式", "cin_gc"),
    ("ARM_20p", "20p", "", "gain", "arm", "CIN", "常见", "C", "CGH", "statistical", "ARM_20q", "", "", "cin_gc"),
    ("ARM_19q", "19q", "", "gain", "arm", "CIN", "常见", "C", "CGH", "statistical", "", "", "含 CCNE1 位点", "cin_gc"),
    ("ARM_17q", "17q", "", "gain", "arm", "CIN", "常见", "C", "CGH", "statistical", "", "", "含 ERBB2 位点", "cin_gc"),

    # ---------------- 臂级缺失
    ("ARM_4q", "4q", "", "loss", "arm", "all", "常见", "C", "CGH+WES", "statistical", "ARM_6q", "", "与 6q 缺失常同时出现（AFPGC 也报）", "afpgc"),
    ("ARM_5q", "5q", "", "loss", "arm", "all", "常见", "C", "CGH", "statistical", "", "", "含 APC/PIK3R1", "cgh_gc"),
    ("ARM_6q", "6q", "", "loss", "arm", "all", "常见", "C", "CGH+WES", "statistical", "ARM_4q", "", "", "afpgc"),
    ("ARM_8p", "8p", "", "loss", "arm", "all", "常见", "C", "CGH", "statistical", "", "", "常与 8q 获得同时出现（等臂染色体式改变）", "cgh_gc"),
    ("ARM_9p", "9p", "", "loss", "arm", "all", "常见", "B", "CGH+WES", "statistical", "DEL_CDKN2A,ARM_17p", "", "9p 缺失的核心是 9p21.3；9p 整臂缺失比单基因缺失更常见", "cin_gc"),
    ("ARM_14q", "14q", "", "loss", "arm", "CIN", "常见", "C", "CGH", "statistical", "", "", "", "cgh_gc"),
    ("ARM_17p", "17p", "", "loss", "arm", "all", "最常见", "B", "CGH+WES", "statistical", "DEL_TP53,ARM_9p", "", "含 TP53；17p LOH 是胃癌最高频的缺失", "cin_gc"),
    ("ARM_18q", "18q", "", "loss", "arm", "all", "常见", "B", "CGH+WES", "statistical", "DEL_SMAD4", "", "含 SMAD4/DCC；肠型更常见", "cgh_gc"),
    ("ARM_21q", "21q", "", "loss", "arm", "all", "较少", "C", "CGH", "statistical", "", "", "", "cgh_gc"),
]

SUBGRADE = {"A": 1.0, "B": 0.5, "C": 0.2}

# hg38 着丝粒近似区间（用于把基因分到 p/q 臂）
CENTROMERE = {
    "chr1": (121.7, 125.1), "chr2": (91.8, 96.0), "chr3": (87.8, 94.0),
    "chr4": (48.2, 51.8), "chr5": (46.1, 51.4), "chr6": (58.5, 62.6),
    "chr7": (58.1, 62.1), "chr8": (43.2, 47.2), "chr9": (42.2, 47.3),
    "chr10": (38.0, 41.6), "chr11": (51.0, 55.8), "chr12": (33.2, 37.8),
    "chr13": (16.5, 18.9), "chr14": (16.1, 18.2), "chr15": (17.5, 20.5),
    "chr16": (35.3, 38.4), "chr17": (22.7, 27.4), "chr18": (15.4, 21.5),
    "chr19": (24.2, 28.1), "chr20": (25.7, 30.4), "chr21": (10.9, 13.0),
    "chr22": (13.7, 17.4),
}


def genes_on_arm(bed, arm):
    """arm 形如 '8q' / '9p'；返回落在该臂上的 panel 基因"""
    import re
    m = re.fullmatch(r"(\d+)([pq])", arm)
    if not m:
        return []
    chrom, side = "chr" + m.group(1), m.group(2)
    if chrom not in CENTROMERE:
        return []
    c_lo, c_hi = CENTROMERE[chrom]
    sub = bed[bed.chr == chrom]
    mb = sub.start / 1e6
    sel = sub[(mb < c_lo)] if side == "p" else sub[(mb > c_hi)]
    return sorted(sel.gene.tolist())


def main():
    bed = pd.read_csv(BED, sep="\t", header=None,
                      names=["chr", "start", "end", "gene"])
    bed["gene"] = bed.gene.str.strip()
    g2c = {r.gene: (r.chr, int(r.start), int(r.end)) for r in bed.itertuples()}

    rows = []
    for (eid, band, genes, etype, gran, sub, freq, lvl, evty, ptype,
         cooc, mutex, note, src) in E:
        glist = [g for g in genes.split(",") if g]
        covered, miss = [], []
        for g in glist:
            (covered if g in g2c else miss).append(g)
        if gran == "gene" or glist:
            chr_, s, e = None, None, None
            if covered:
                cs = [g2c[g] for g in covered]
                chr_ = cs[0][0]
                s = min(x[1] for x in cs)
                e = max(x[2] for x in cs)
        else:
            chr_, s, e = None, None, None
        pos = "yes" if covered and not miss else ("partial" if covered else "no")
        arm_genes = genes_on_arm(bed, band) if gran == "arm" else []
        if gran == "arm":
            pos = "arm-mapped" if arm_genes else "arm-no-gene"
        rows.append({
            "event_id": eid, "cytoband": band,
            "genes": ";".join(glist),
            "chr": chr_, "start": s, "end": e,
            "event_type": etype, "granularity": gran, "subtype": sub,
            "frequency": freq, "evidence_level": lvl,
            "evidence_type": evty, "pairing_type": ptype,
            "cooccur_with": cooc, "mutually_exclusive_with": mutex,
            "weight": SUBGRADE[lvl],
            "panel_covered": pos,
            "panel_genes_on_event": ";".join(arm_genes) if gran == "arm" else ";".join(glist),
            "panel_missing_genes": ";".join(miss),
            "note": note, "source_key": src,
        })

    os.makedirs("data/prior", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"写出 {OUT_CSV}  {len(df)} 行")
    print(df.groupby(["event_type", "granularity"]).size().to_string())
    print("\n证据级分布:", df.evidence_level.value_counts().to_dict())
    print("面板覆盖:", df.panel_covered.value_counts().to_dict())

    meta = {
        "description": "胃癌 CNV 先验表（gene/locus/arm 三级）",
        "coordinates": "来自 code_261204/resources/panel520.chr.bed（gene body, hg38）",
        "pairing_type": {
            "physical": "同一扩增子/缺失位点，CN 必然相同（硬配对）",
            "statistical": "跨样本统计共现，软配对（可被数据推翻）",
            "none": "单事件",
        },
        "evidence_level": {"A": "指南/常规临床检测", "B": "大样本或湿实验验证",
                            "C": "队列统计/教科书印象"},
        "sources": {
            "tcga_stad": "TCGA STAD, Nature 2014 (Bass et al.)",
            "realworld_kr": "Korean real-world GC genomic landscape, JCO PO 2025",
            "mtap_gastric": "MTAP loss in GI cancers, Sci Rep 2026",
            "9p21_tma": "9p21 deletion TMA (3,922 tumors), 2024",
            "afpgc": "AFPGC WES, Nat Commun 2021 (s41467-021-24170-0)",
            "cin_gc": "Chromosomal instability in gastric cancer (review)",
            "cgh_gc": "Gastric cancer CGH studies (Wu et al. 2001 等)",
            "ebv": "EBV-positive gastric cancer landscape, Gastric Cancer 2021",
            "molec_path": "Molecular pathology of gastroesophageal cancer",
            "literature": "综述/队列汇总，未逐条核实",
        },
    }
    json.dump(meta, open(OUT_META, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"写出 {OUT_META}")


if __name__ == "__main__":
    main()
