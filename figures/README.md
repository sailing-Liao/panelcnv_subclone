# 汇报用图（3 张）

统一配色：**蓝 = 观测　红 = 模型预测　灰 = 参考线**

| 图 | 文件 | 数据 |
|---|---|---|
| 图 1 · 一个样本的观测与拟合 | `fig1_obs_fit.png` / `.svg` | `fig1_obs_fit.csv` |
| 图 2 · 全队列留出得分差 | `fig2_cohort.png` / `.svg` | `fig2_cohort.csv` |
| 图 3 · 逐基因 CN 后验 | `fig3_posterior.png` / `.svg` | `fig3_posterior.csv` |

生成脚本：`scripts/92_fig1.py`、`94_fig2.py`、`93_fig3.py`（字体统一在 `scripts/_font.py`）

## 图 1 · PT19 的观测与拟合

- **样本**：PT19，K=2，ρ=0.447，克隆比例 w = 0.20 / 0.80
- **事件**：ARM_17q（gain）、ARM_9p（loss）、ARM_4q（loss）、ARM_20q（gain，BAF 弱）
- **上栏**：逐基因观测平均 CN（蓝点）、事件均值（蓝实线）、模型预测混合 CN（红虚线）、二倍体参考（灰点线）
- **下栏**：该事件的杂合 SNP 的 BAF（蓝点）、模型预测的两条 BAF 参考线（红虚线）
- **要讲**：同一组 w 同时解释 4 个方向不同、BAF 强弱不同的区段

CSV 字段：`event, gene, cbar, sig, event_mean_cbar, model_mixed_CN, model_state, w, K, model_baf_p1, model_baf_p2`；SNP 行另有 `snp_baf, snp_depth, kind="snp"`

## 图 2 · 全队列留出得分差

- **数据**：`data/panel27/joint_v2.csv` 的 `test_K1/2/3`
- **左栏**：`test_K2 − test_K1`，阈值 −10
- **右栏**：`test_K3 − test_K2`，阈值 +10
- **右端**：每例最终选的 K
- **要讲**：加第 2 个克隆后留出观测明显变好（22/26 超过 +10）；再加第 3 个几乎没有改善（仅 1/26 超过 +10）
- **注意**：这是**事件内 SNP 留出**（双向 × 2 次重复），不是独立区段留出

CSV 字段：`sample, test_K1, test_K2, test_K3, d21, d32, K`

## 图 3 · 逐基因 CN 后验

- **样本**：同图 1（PT19）
- **两个热图**：克隆 A（w=0.20）和克隆 B（w=0.80），共用 0–1 色标
- **横轴**：整数 CN 0–10；**纵轴**：10 个基因
- **上 5 行**：后验集中（MTAP/CDKN2A 缺失、MET/EGFR/CCND1 正常）
- **下 3 行**：后验分散（TOP2A、CCNE1、MAPK3，多种解释并存）
- **要讲**：最后交付的就是这张概率表；哪些基因能下结论、哪些不能

CSV 字段：`sample, gene, clone, w, cbar, event, note, maxP, P_CN0..P_CN10`
