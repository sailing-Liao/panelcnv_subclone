# 胃癌 panel 亚克隆分解（subclone）

> **术语与符号以 [`docs/00_术语与符号.md`](docs/00_术语与符号.md) 为唯一权威。**
> `w` = 克隆占**肿瘤细胞**的比例；`clone_k_pct` = 克隆占**全样本**的比例（$100\rho w_k$）。

用 520 基因胃癌靶向 panel（27 例配对 T/N BAM）+ 文献 CNV 事件先验，
做「正常细胞 + 克隆A + 克隆B」的比例分解，并把结果推到逐基因的克隆 CN。

**本目录自包含**（约 53 MB），含输入副本、脚本、结果、文档。

---

## 0. 一条命令跑完

```bash
/root/miniconda3/bin/python scripts/50_pipeline.py            # 只补缺失步骤
/root/miniconda3/bin/python scripts/50_pipeline.py --force    # 全部重跑
# 输出 data/panel27/final_report.csv
```

## 1. 当前结论（截至 v3）

| 能力 | 状态 | 关键数字 |
|---|---|---|
| **纯度 ρ** | ✅ | BAF-LOH 独立估计，26/27 例；与 FACETS r=0.765 |
| **克隆数 K** | ✅ | **树约束下 K=3 是拐点**：R² 0.62→0.92，K=4 无增益（docs/32）|
| **系统树** | ✅ | 20 例"一外群+两姊妹"，R² 0.92 |
| **克隆比例 $w$** | ⚠️ | 拟合参数，不是细胞比例 |
| **事件归属** | ✅ | 事件级 HMM 后验 **0.87**（后验>0.8 占 70%）|
| **纯合缺失 (0,0)** | ✅ | 单克隆 CN=0、双克隆 (0,0)，后验 0.87–1.00 |
| **逐基因 CN** | ⚠️ | 单克隆后验 0.92；双克隆 0.56–0.74，歧义集合如实输出 |
| **绝对 CN / 倍性** | ⚠️ | c_med 固定为 2（数据偏好，见 docs/25） |
| K≥3 | ❌ | K=3 相对 K=2 改善中位仅 1.00× |

**外部验证**：3 个 IHC 确认 MTAP 缺失的样本，全部被高置信度判为 **CN=0**
（PT19 0.986 / PT21 1.000 / PT25 0.999）。

> ⚠️ **v3 修正了三条 bug**（CNLOH 纯度公式、K=1/K=2 口径、单克隆被塞第二克隆），
> 数字与 v2 有实质差异，见 `docs/26`。旧结论（17 双克隆、61 个 (0,0)、43% 唯一）**已作废**。

---

## 2. 数据流

```
data/external/baf_sites_27.tsv        杂合位点（已复制进本目录）
        │
        ├── 27_rho_from_baf.py ─────► data/panel27/rho_from_loh_baf.csv   (ρ)
        └── 28_baf_per_event.py ────► data/panel27/baf_per_event.csv

data/panel27/counts/counts.tsv        multicov 原始计数
        │
        ▼  29_build_r_matrix.py（调用 vendor/A2_normalize.py）
data/panel27/r_matrix_fixed.tsv       每基因 r（GC 校正 + 中位中心化）
        │
        ▼  17_subclone_ccf.py
data/panel27/subclone_ccf.csv         每样本×每事件的 dev / se
        │
        ├── 18_baf_states.py ───────► baf_states.csv（等位状态）
        │
        ▼  30_adaptive_k_v2.py        ★ 克隆比例（v3 修正）
data/panel27/adaptive_k_v2.csv
        │
        ├── 24_consistency.py ──────► consistency_*.csv（自洽性）
        ├── 36_hmm_events.py ───────► hmm_events.csv（事件级 HMM）
        │
        ▼  38_gene_hmm_v3.py          ★ 逐基因 CN（K=1 单状态 / K=2 全状态 + 距离加权 HMM）
data/panel27/gene_cn_v3.csv
```

---

## 3. 脚本顺序

### 数据准备（一次性）
| 脚本 | 作用 | 输出 |
|---|---|---|
| `15_prepare_panel_data.py` | 修正 BED、pairs27 | `data/panel/`、`pairs27.tsv` |
| `16_run_multicov.py` | 可续跑 multicov | `counts/` |
| `29_build_r_matrix.py` | 归一化 | `r_matrix_fixed.tsv` |
| `13_build_gastric_prior.py` | 建先验表 | `data/prior/gastric_cnv_prior.csv` |
| `14_prior_alignment.py` | 先验 × 数据对齐 | `prior_alignment_27.csv` |
| `28_baf_per_event.py` | 事件级 BAF | `baf_per_event.csv` |
| `27_rho_from_baf.py` | **纯度 ρ** | `rho_from_loh_baf.csv` |

### 核心分析
| 脚本 | 作用 | 输出 |
|---|---|---|
| `17_subclone_ccf.py` | 事件偏差 | `subclone_ccf.csv` |
| `18_baf_states.py` | 等位状态 | `baf_states.csv` |
| **`30_adaptive_k_v2.py`** | **克隆比例（当前）** | **`adaptive_k_v2.csv`** |
| `24_consistency.py` | 自洽性 | `consistency_*.csv` |
| **`38_gene_hmm_v3.py`** | **逐基因 CN（当前）** | **`gene_cn_v3.csv`** |
| `36_hmm_events.py` | 事件级 HMM | `hmm_events.csv` |
| `39_holdout_events.py` | 事件留出验证 | `holdout_events.csv` |
| **`40_regression.py`** | **回归测试（17 项）** | 控制台 |

### 已被取代（保留供对照）
| 脚本 | 说明 |
|---|---|
| `23_adaptive_k.py` | v1，观测模型用小信号近似，**已作废**（10/27 分类不同） |
| `19–22` | K=2 网格求解、克隆结构、矩阵分解 |
| `25/26/31/32` | 闭环补事件、全基因拟合（覆盖 18%→100% 的尝试） |
| `33/34` | 无 HMM 的整数对解法 |
| `35` | 全局 σ 的 HMM（σ 估错，后验仅 0.48） |
| `37` | 三角约束版 HMM（逐基因强制 CA≥CB，**已作废**） |

### 早期方法学（scDNA / 伪 bulk）
`03–12`：CopyKit、rcCAE、伪 bulk 生成、NNLS、NMF、可辨识性证明、配对实验

### 验证
`00_verify_all.py`（15 项检查）、`verify_v0_1.py`

---

## 4. 结果 ↔ 文档

| 文档 | 内容 |
|---|---|
| `01–05` | 模型梳理、可辨识性证明、概念定义 |
| `06` | 老工具的精确数学 |
| `07–08` | 两个队列资产、配对关系 |
| `09–10` | 先验表构建与对齐 |
| `11–12` | 真实数据首次尝试、BAF 接入 |
| `13–14` | 事件级枚举、克隆结构 |
| `15–17` | BAF 通道、K=3、κ→ρ 与 c_med 失败 |
| `18–19` | 三组分分解、自适应 K v1 |
| `20` | 闭环扩展结果 |
| **`21`** | **审阅意见修订（v2）与 v1/v2 差异** |
| **`22`** | **全基因归属与分辨率极限** |
| **`23`** | **逐基因克隆 CN：整数对解法** |
| **`24`** | **距离加权 HMM** |
| **`25`** | **三角约束 + 纯合缺失判定 + σ 修正** |
| `26` | 评审修订 v3（三条 bug） |
| `27` | K 选择的口径问题 |
| `28` | **K=1..5 扫描** |
| `29` | **建树（子集和模型）** |

---

## 5. 关键文件

| 文件 | 内容 |
|---|---|
| `data/panel27/r_matrix_fixed.tsv` | 每基因 r（14,040 行） |
| `data/panel27/rho_from_loh_baf.csv` | **纯度 ρ（26/27）** |
| `data/panel27/adaptive_k_v2.csv` | **★ 正常%/克隆A%/克隆B%（27 行）** |
| **`data/panel27/gene_cn_v3.csv`** | **★ 逐基因 CN（单克隆 CN / 双克隆 c_A,c_B）+ 后验 + 歧义集合** |
| `data/panel27/hmm_tri_gene.csv` | v2 三角约束版（已作废，保留对照） |
| `data/panel27/baf_states.csv` | 等位状态 |
| `data/prior/gastric_cnv_prior.csv` | 44 个事件先验表 |

---

## 6. 复现

```bash
cd /personal_fast_storage/subclone
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/bin/python

$PY scripts/29_build_r_matrix.py       # counts -> r_matrix
$PY scripts/28_baf_per_event.py        # 事件级 BAF
$PY scripts/27_rho_from_baf.py         # ρ
$PY scripts/17_subclone_ccf.py         # 事件偏差
$PY scripts/18_baf_states.py           # 等位状态
$PY scripts/30_adaptive_k_v2.py        # ★ 克隆比例
$PY scripts/38_gene_hmm_v3.py          # ★ 逐基因 CN
$PY scripts/40_regression.py           # 回归测试
```

---

## 7. 外部依赖

**已复制进本目录**：`data/external/baf_sites_27.tsv`（1.4 MB）

**仍需外部路径**（仅重建上游时需要，产物已在本地）：
- `/projects/.../BeiZhong`：240 GB BAM pileup，只被 `16_run_multicov.py` 用到
- `GC_zgca_hy_cnv_try/code_261204/resources/panel520.chr.bed`：只被 `13` 用到

---

## 8. 已知边界（重要）

1. **倍性 c_med 不可从数据识别**——中心化后 `median(c̄)=c_med` 恒等成立。
   现固定 **c_med=2**：在 CN≤3/≤4 限制下，c_med=2 的整数格自洽率最高（docs/25）。
2. **单基因的 (c_A,c_B) 在 w≈0.5 时不可分**——只能定 $c_A+c_B$。
   双克隆样本中唯一解仅 18–42%，其余输出**歧义集合**（如 `(2,2)/(3,1)`）。
3. **A/B 身份在样本层面定**，逐基因不强制 $c_A\ge c_B$（实测 CA>CB 726 个、CA<CB 714 个并存）。
4. **AMP 状态只标"超出常规"**，不给具体拷贝数。
5. **QC**：count_T 和 count_N 均需 ≥2000；GATA4(584/806)、HLA-C(328/72) 已剔除。
6. **v1/v2 结果作废**：`adaptive_k.csv`（v1，小信号近似）与 `hmm_tri_gene.csv`（v2，逐基因三角约束）
   均已被 v3 取代，保留仅供对照。

---

## 9. 尚未解决

- K≥3（K=3 相对 K=2 改善中位 1.00×）
- 绝对 CN 尺度（依赖 c_med）
- 克隆进化树
- 基因级覆盖：18% 先验事件的结论扩展到 82% 时可信度下降
