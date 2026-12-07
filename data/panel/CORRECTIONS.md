# panel 数据修正记录

**原则**：原始文件一律只读；所有修正落在本项目 `data/` 下，可追溯到字节级。

- 原始 BED：`/personal_fast_storage/GC_zgca_hy_cnv_try/code_261204/resources/panel520.NC.bed`（**未修改**）
- 本项目副本：`data/panel/panel520.NC.fixed.bed`

| 编号 | 对象 | 修改 | 说明 |
|---|---|---|---|
| C1 | BED 染色体 accession | `NC_000018.12` → `NC_000018.10` | **影响 7 行**：YES1, GATA6, PIK3C3, SMAD2, SMAD4, MALT1, BCL2。不修则整条 18q 的 27 个样本读数全为 0 |
| C1b | accession 格式 | 全部符合 `NC_######.##` | 脚本自检 |
| C2 | CDKN2A / CDKN2B | `UNSTABLE=True → False` | 有 29k / 10k reads，是主动排除而非无覆盖；`sd_excess` 原值保留 |
| C0 | gene_gc_capture_hg38.csv | 原样拷贝 | 未修改 |
| P | 27 对 BAM 映射 | 从 private_mapping 展开 `$DATA_ROOT` | 54 个 BAM + .bai 全部存在 |

## 关于 PTEN（**不是 bug**）

之前判断"PTEN 列损坏"是错的。实测：

```
samtools view BP2002015F_S6 NC_000010.11:87862637-87971930 | MAPQ 分布
   28266 reads  MAPQ = 0
       2 reads  MAPQ = 60
```

PTEN 在 10q23，有一个高度同源的假基因 **PTENP1（9p13）**，导致绝大多数 reads 多重比对、MAPQ=0。
流程用 `-q 1` 过滤低质量比对，所以 PTEN 永远只剩 ~2 条 reads。

**结论：PTEN 在这套 panel + 短读长上不可用**，不是数据错误，也不该修——
把它加回 blacklist，等 WGS/长读长再说。

## 结果对比（新旧计数矩阵）

| 指标 | 旧 | 新 |
|---|---|---|
| ok 行 | 11,448 | **11,931**（+483） |
| 丢失可用行 | — | **0** |
| 两边都 ok 的 r 相关 | — | **0.9903** |
| 中位 \|Δr\| | — | 0.0197 |

新增可用的 19 个基因：BCL2, BTG1, CDKN2A, CDKN2B, DOT1L, FOXA1, GID4, GNA11, H3C13,
MALT1, MYOD1, NKX2-1, NOTCH1, PHOX2B, PIK3C3, SH2B3, SMAD2, SMAD4, YES1
