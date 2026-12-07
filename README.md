# 胃癌 panel 亚克隆分解（subclone）

用 520 基因的胃癌靶向 panel（27 例配对 T/N BAM）+ 文献 CNV 先验表，
做「正常细胞 + 克隆A + 克隆B」的比例分解。

**本目录自包含**：42 MB，139+ 文件，含全部输入副本、脚本、结果和文档。

---

## 1. 一句话结论

- ✅ 事件层自洽（R² 0.84），克隆归属可信
- ✅ 纯度 ρ 可从 BAF 的 LOH 区独立估出（与 FACETS r=0.765）
- ✅ 可输出 正常% / 克隆A% / 克隆B%（16 例双克隆、9 例单克隆）
- ❌ 绝对 CN 与倍性 c_med 不可识别（数据信息上限，非算法问题）
- ❌ 基因层解释力有限（事件模型 20%，加比例反套约 47–50%）

---

## 2. 数据流

```
外部原始数据（已复制关键副本进本目录）
  ├─ /projects/.../BeiZhong  BAM pileup 240 GB   ← 只在 16 步读过，产物已在 counts/
  └─ GC_zgca_hy_cnv_try     旧工具 / BAF / FACETS
          │
          ▼  16_run_multicov.py → 15_prepare_panel_data.py
data/panel27/counts/counts.tsv          520 基因 × 27 对 T/N 计数
          │
          ▼  29_build_r_matrix.py（调用 vendor/A2_normalize.py）
data/panel27/r_matrix_fixed.tsv         每基因 r（GC 校正 + 中位中心化）
          │
          ├─ 28_baf_per_event.py ──────────► baf_per_event.csv
          └─ 27_rho_from_baf.py ───────────► rho_from_loh_baf.csv  (ρ)
          │
          ▼  17_subclone_ccf.py（事件聚合 + CCF）
data/panel27/subclone_ccf.csv           每样本 × 每事件的 dev / se / delta
          │
          ▼  23_adaptive_k.py（先验 + 枚举 + 自适应 K）
data/panel27/adaptive_k.csv             ★ 最终三组分比例
          │
          ▼  24_consistency.py
consistency_event.csv / consistency_gene.csv   （自洽性）
```

---

## 3. 脚本顺序（按需运行）

### 数据准备（只需跑一次）
| 脚本 | 作用 | 输入 → 输出 |
|---|---|---|
| `15_prepare_panel_data.py` | 修正 BED、生成 pairs27 | 旧工具 → `data/panel/`、`data/panel27/pairs27.tsv` |
| `16_run_multicov.py` | 可续跑的 multicov | BAM → `counts/` |
| `29_build_r_matrix.py` | 归一化 | `counts.tsv` → `r_matrix_fixed.tsv` |
| `13_build_gastric_prior.py` | 建先验表 | 文献 → `data/prior/gastric_cnv_prior.csv` |
| `14_prior_alignment.py` | 先验 × 数据对齐 | → `prior_alignment_27.csv` |
| `28_baf_per_event.py` | 事件级 BAF | → `baf_per_event.csv` |
| `27_rho_from_baf.py` | **纯度 ρ** | → `rho_from_loh_baf.csv` |

### 核心分析
| 脚本 | 作用 | 输出 |
|---|---|---|
| `17_subclone_ccf.py` | 事件 CCF | `subclone_ccf.csv` |
| `18_baf_states.py` | 等位状态判定 | `baf_states.csv` |
| **`23_adaptive_k.py`** | **自适应 K，最终三组分** | **`adaptive_k.csv`** |
| `24_consistency.py` | 自洽性检验 | `consistency_*.csv` |
| `25_iterative_expand.py` | 闭环补事件 | `iterative_expand.csv` |
| `26_gene_level_fit.py` | 全基因联合估比例 | `gene_level_fit.csv` |

### 早期实验（保留，非主线）
`03–12`：scDNA 数据探索、伪 bulk、可辨识性证明、配对实验
`19–22`：K=2 网格求解、克隆结构、矩阵分解（被 23 取代）

### 验证
`00_verify_all.py`（15 项检查）、`verify_v0_1.py`（数学性质）

---

## 4. 结果 ↔ 文档对照

| 文档 | 内容 |
|---|---|
| `docs/01–05` | 模型梳理、可辨识性证明、概念定义 |
| `docs/06` | 老工具的精确数学 |
| `docs/07–08` | 两个队列资产、配对关系 |
| `docs/09–10` | 先验表构建与对齐 |
| `docs/11–12` | 真实数据亚克隆尝试、BAF 接入 |
| `docs/13–14` | 事件级枚举、克隆结构 |
| `docs/15–17` | BAF 通道、K=3、κ→ρ 与 c_med 失败 |
| `docs/18–19` | 三组分分解、**自适应 K 最终表** |
| `docs/20` | 闭环扩展结果 |

---

## 5. 关键文件

| 文件 | 内容 |
|---|---|
| `data/panel27/r_matrix_fixed.tsv` | 每基因 r（14,040 行 = 27×520）|
| `data/panel27/subclone_ccf.csv` | 每样本每事件的偏差 |
| `data/panel27/rho_from_loh_baf.csv` | **纯度 ρ（26/27 例）** |
| `data/panel27/adaptive_k.csv` | **最终：正常%/克隆A%/克隆B%** |
| `data/prior/gastric_cnv_prior.csv` | 44 个事件的先验表 |
| `data/prior/physical_pairs.csv` | 5 组物理配对 |

---

## 6. 复现整条链

```bash
cd /personal_fast_storage/subclone
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/bin/python

$PY scripts/29_build_r_matrix.py      # counts → r_matrix
$PY scripts/28_baf_per_event.py       # 事件级 BAF
$PY scripts/27_rho_from_baf.py        # ρ
$PY scripts/17_subclone_ccf.py        # 事件 CCF
$PY scripts/18_baf_states.py          # 等位状态
$PY scripts/23_adaptive_k.py          # ★ 最终三组分
$PY scripts/24_consistency.py         # 自洽性
```

---

## 7. 外部依赖说明

**已复制进本目录**（`data/external/`）：
- `baf_sites_27.tsv`（1.4 MB）—— ρ 与等位状态的原始输入

**仍需外部路径**（仅重建上游数据时需要）：
- `/projects/xts0010/buckets/zenith-xts0010/BeiZhong`——240 GB BAM pileup，只在 `16_run_multicov.py` 用到；
  其产物 `counts.tsv` 已在本目录，**不做上游重建就不需要它**
- `GC_zgca_hy_cnv_try/code_261204/resources/panel520.chr.bed`——只在 `13_build_gastric_prior.py` 用到；
  先验表已在本目录

**遗留**：有 10 个探索性中间 CSV（`w_vs_cmed.csv`、`arm_partial_*.csv`、`prior_variants.csv` 等）
由临时脚本生成，没有对应 `.py`。它们只支撑 `docs/16–17` 里的分析，不影响主链。

---

## 8. 已知边界

1. **倍性 c_med 不可识别**——中心化后 `median(c̄)=c_med` 恒等成立，方程无信息
2. **绝对 CN 不可得**——δ 固定 ±1，而实测 g 最大 7.76（高水平扩增）
3. **K ≥ 3 不被支持**——K=3 相对 K=2 改善中位仅 1.00×
4. **基因层覆盖有限**——事件只覆盖约 18% 的基因
