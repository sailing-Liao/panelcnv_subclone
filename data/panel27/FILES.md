# data/panel27 文件说明

## 主线（必看）

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `counts/counts.tsv` | 520 基因 × 27 对 T/N 原始计数 | 16 |
| `counts/bam_order.tsv` | T/N 列对应 | 15 |
| `r_matrix_fixed.tsv` | 每基因 r（14,040 行） | **29** |
| `baf_per_event.csv` | 每样本每事件的 BAF 统计 | **28** |
| `rho_from_loh_baf.csv` | **纯度 ρ（26/27 例）** | **27** |
| `subclone_ccf.csv` | 每样本每事件的 dev/se/delta | 17 |
| `baf_states.csv` | 等位状态（CNLOH/HETDEL/HOMDEL/…） | 18 |
| `adaptive_k.csv` | **★ 最终：正常%/克隆A%/克隆B%** | 23 |
| `consistency_event.csv` | 事件级自洽性 | 24 |
| `consistency_gene.csv` | 基因级自洽性 | 24 |
| `iterative_expand.csv` | 闭环补事件的迭代记录 | 25 |
| `gene_level_fit.csv` | 全基因联合估比例 | 26 |
| `gene_level_assign.csv` | 每个基因的归属 | 26 |

## 过程文件（探索性，无对应脚本）

| 文件 | 内容 | 支撑文档 |
|---|---|---|
| `subclone_bic.csv` | BIC 选 K（已被 23 取代） | 11 |
| `subclone_bic_baf.csv` | BAF 修正后的 BIC | 12 |
| `ccf_per_event.csv` | CCF 初版 | 11 |
| `ccf_combined.csv` | 深度+BAF 双通道合成 | 15 |
| `k2_event_level.csv` | 事件级 K=2 拟合（已被 23 取代） | 13 |
| `w_vs_cmed.csv` | w 对 c_med 的敏感性 | 17 |
| `absolute_cn_from_bafrho.csv` | 用 ρ 反推绝对 CN（失败） | 16 |
| `arm_partial_check.csv` | 臂级子段检查 | 16 |
| `arm_partial_model.csv` | 子段模型 | 16 |
| `prior_variants.csv` | 先验加权对比 | 16 |
| `A_k2_with_baf.csv` / `B_k3.csv` / `C_kappa_to_rho.csv` | 三步结果 | 15 |
| `clone_structure_*.csv` / `clone_genotypes.csv` | 克隆结构（已被 23 取代） | 14 |
| `matrix_decomp.csv` | 三组分分解（已被 23 取代） | 18 |
| `subclone_summary.csv` | CCF 汇总 | 11 |
| `pairs27.tsv` | 27 对样本清单 | 15 |
