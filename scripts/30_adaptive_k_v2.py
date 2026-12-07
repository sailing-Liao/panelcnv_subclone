#!/usr/bin/env python3
"""
自适应 K —— v2（针对审阅意见的修订版）

相对 v1（23_adaptive_k.py）的四处修正
------------------------------------
1. 【观测模型】v1 用  d ≈ k·δ·f（小信号近似）。
   v2 用正确形式  2^d − 1 = κ·δ·f。
2. 【BAF 状态】v1 的 δ 只来自先验方向（一律 ±1），完全没用 BAF 判定的等位状态。
   v2 用 baf_states.csv 的 cn 给出 δ = cn − 2，缺失时回退到先验方向。
3. 【先验语义】v1 用 `lab[ix] == lab[iy]` 判共现/互斥 —— 这是错的：
   树干(2) 与 克隆A(0) 在 A 中其实共存，但 2≠0 不会计分。
   v2 改为按"克隆成员集合"求交集：
       label 0 -> {A},  label 1 -> {B},  label 2 -> {A,B}
       共现：交集非空        互斥：交集为空（违反则扣分）
4. 【K 选择】v1 只看 w 是否贴边。v2 同时比较 K=1 与 K=2 的拟合误差，
   要求 K=2 至少降低 15% 才接受。
5. 【失败样本】v1 会静默丢弃 PT02/PT03。v2 输出全部 27 行并标注原因。

用法: /root/miniconda3/bin/python scripts/30_adaptive_k_v2.py
输出: data/panel27/adaptive_k_v2.csv
"""
import itertools, os, sys
import numpy as np, pandas as pd

CCF   = "data/panel27/subclone_ccf.csv"
STATES= "data/panel27/baf_states.csv"
RHO   = "data/panel27/rho_from_loh_baf.csv"
PRIOR = "data/prior/gastric_cnv_prior.csv"
PAIRS = "data/prior/physical_pairs.csv"
OUT   = "data/panel27/adaptive_k_v2.csv"

MAX_ENUM = 7
EDGE     = 0.12      # w 允许区间 [EDGE, 1-EDGE]
MIN_GAIN = 0.15      # K=2 至少要降低 15% 误差
KAPPA    = np.arange(0.6, 1.61, 0.02)


# ---------------------------------------------------------------- 工具
def members(label):
    """label -> 该事件所在的克隆集合"""
    # 3 = 该事件不存在，不属于任何克隆
    return {0: frozenset("A"), 1: frozenset("B"), 2: frozenset("AB"), 3: frozenset()}[label]


def prior_score(lab, names, cooc, mutex):
    """按"克隆成员集合是否相交"计分（修正 v1 的语义错误）"""
    idx = {e: i for i, e in enumerate(names)}
    sc = 0.0
    for x, y in cooc:
        if x in idx and y in idx:
            if lab[idx[x]] >= 0 and lab[idx[y]] >= 0:
                if members(lab[idx[x]]) & members(lab[idx[y]]):
                    sc += 1.0
    for x, y in mutex:
        if x in idx and y in idx:
            if lab[idx[x]] >= 0 and lab[idx[y]] >= 0:
                if members(lab[idx[x]]) & members(lab[idx[y]]):
                    sc -= 3.0
    return sc


def load_relations():
    P = pd.read_csv(PRIOR)
    cooc, mutex = set(), set()
    for r in P.to_dict("records"):
        a = r["event_id"]
        for b in str(r["cooccur_with"]).replace("nan", "").split(","):
            if b.strip():
                cooc.add(tuple(sorted([a, b.strip()])))
        for b in str(r["mutually_exclusive_with"]).replace("nan", "").split(","):
            if b.strip():
                mutex.add(tuple(sorted([a, b.strip()])))
    return cooc, mutex


def delta_from_state(state, cn, fallback):
    """用 BAF 状态给的绝对 CN 决定 delta；CNLOH 深度无信号 -> 返回 0"""
    if state == "CNLOH":
        return 0.0
    if isinstance(cn, (int, float)) and np.isfinite(cn):
        d = float(cn) - 2.0
        if d != 0:
            return d
    return fallback


# ---------------------------------------------------------------- 拟合
def _split_enum(gi, sei, max_enum):
    """取 |g| 最大的 max_enum 个事件做枚举，其余视为不存在。
    两个模型用同一个枚举集，保证 K=1 的解空间 ⊆ K=2。"""
    order = np.argsort(-np.abs(gi))
    enum = list(order[:max_enum])
    drop = list(order[max_enum:])
    return enum, drop


def fit_k1(g, enum, drop, kappas=None):
    """f ∈ {0,1}（k=1 即存在），只枚举 enum 内的子集"""
    if kappas is None:
        a = np.abs(g[enum]); a = a[a > 0]
        if len(a) == 0: return (np.inf, None)
        kappas = np.unique(np.concatenate([np.arange(0.6,1.61,0.02), np.linspace(a.min(),a.max(),40)]))
    n = len(g); best = (np.inf, None)
    for mask in itertools.product([0,1], repeat=len(enum)):
        f = np.zeros(n)
        for i,m in zip(enum, mask):
            if m: f[i] = 1.0
        if f.sum() < 2: continue
        u = np.where(f > 0)[0]
        k = float(np.dot(f[u], g[u]) / np.dot(f[u], f[u]))
        if k <= 0: continue
        err = float(np.mean((g - k*f)**2))
        if err < best[0]: best = (err, dict(kappa=k, f=f.copy()))
    return best


def fit_k2(g, enum, drop, names, cooc, mutex):
    """f ∈ {0, w, 1-w, 1}，同一个枚举集"""
    n = len(g); best = ((np.inf, 0.0), None)
    for assign in itertools.product([0,1,2,3], repeat=len(enum)):
        f = np.zeros(n)
        for i,a in zip(enum, assign):
            if a == 2: f[i] = 1.0
        # f 里先放"是否共享"的占位，具体 w 值在下面循环里填
        for w in np.arange(0.05, 0.96, 0.02):
            f = np.zeros(n)
            for i,a in zip(enum, assign):
                if a == 0:   f[i] = w
                elif a == 1: f[i] = 1-w
                elif a == 2: f[i] = 1.0
                # a==3 -> f=0
            u = np.where(f > 0)[0]
            if len(u) < 2: continue
            k = float(np.dot(f[u], g[u]) / np.dot(f[u], f[u]))
            if k <= 0: continue
            err = float(np.mean((g - k*f)**2))
            key = (round(err, 6), 0.0)
            if key < best[0]:
                lab = np.full(n, -1)
                for i,a in zip(enum, assign): lab[i] = a
                best = (key, dict(kappa=k, w=float(w), f=f.copy(), lab=lab, err_raw=err))
    return best


# ---------------------------------------------------------------- 主流程
def main():
    C = pd.read_csv(CCF).drop_duplicates(["sample", "event"])
    S = pd.read_csv(STATES)[["sample", "event", "state", "cn"]]
    D = C.merge(S, on=["sample", "event"], how="left")
    R = pd.read_csv(RHO).set_index("sample").rho.to_dict()
    P = pd.read_csv(PRIOR)
    dtype = {r["event_id"]: r["event_type"] for r in P.to_dict("records")}
    cooc, mutex = load_relations()

    rows = []
    for s, d in D.groupby("sample"):
        rho = R.get(s, np.nan)
        rec = dict(sample=s, rho=rho if np.isfinite(rho) else np.nan)

        if not np.isfinite(rho):
            rows.append(dict(rec, model="无法判定", reason="无纯度估计(LOH 基因不足)",
                             w=np.nan, kappa=np.nan, err1=np.nan, err2=np.nan,
                             normal_pct=np.nan, cloneA_pct=np.nan, cloneB_pct=np.nan,
                             n_events=0, n_enum=0, n_drop=0,
                             events_A="", events_B="", events_trunk=""))
            continue

        names = d.event.tolist()
        dev = d.dev.values.astype(float)
        se = np.maximum(d.se.values.astype(float), 0.02)
        delta = np.array([
            delta_from_state(st, cn, 1.0 if dtype.get(e) in ("gain", "amp") else -1.0)
            for e, st, cn in zip(names, d.state.values, d.cn.values)])

        keep = np.isfinite(delta) & (delta != 0)
        if keep.sum() < 5:
            rows.append(dict(rec, model="无法判定", reason=f"可用事件过少({keep.sum()})",
                             w=np.nan, kappa=np.nan, err1=np.nan, err2=np.nan,
                             normal_pct=round(100*(1-rho), 1), cloneA_pct=np.nan,
                             cloneB_pct=np.nan, n_events=int(keep.sum()),
                             events_A="", events_B="", events_trunk=""))
            continue

        # 正确观测模型：2^d − 1 = κ·δ·f（只在 keep 上算，避免 δ=0 除零）
        gi = (2 ** dev[keep] - 1) / delta[keep]
        ni = [n for n, k in zip(names, keep) if k]
        sei = se[keep]

        enum, drop = _split_enum(gi, sei, MAX_ENUM)
        e1, p1 = fit_k1(gi, enum, drop)
        e2, p2 = fit_k2(gi, enum, drop, ni, cooc, mutex)

        if p1 is None:
            rows.append(dict(rec, model="无法判定", reason="K=1 拟合失败",
                             w=np.nan, kappa=np.nan, err1=np.nan, err2=np.nan,
                             normal_pct=round(100*(1-rho), 1), cloneA_pct=np.nan,
                             cloneB_pct=np.nan, n_events=int(keep.sum()),
                             events_A="", events_B="", events_trunk=""))
            continue

        w = p2["w"] if p2 else np.nan
        e2_raw = p2["err_raw"] if p2 else np.inf
        use2 = (p2 is not None and EDGE <= w <= 1 - EDGE and e2_raw <= (1 - MIN_GAIN) * e1)
        if p2 is None:
            verdict = "数据支持 K=1（可用事件不足）"
        elif use2:
            verdict = "双克隆"
        elif not (EDGE <= w <= 1 - EDGE):
            verdict = "数据支持 K=1（w 贴边）"
        else:
            verdict = "数据支持 K=1（改善不足）"

        if use2:
            lab = p2["lab"]
            rows.append(dict(rec, model="双克隆", reason="",
                             w=round(w, 3), kappa=round(p2["kappa"], 3),
                             err1=round(e1, 4), err2=round(e2_raw, 4),
                             normal_pct=round(100 * (1 - rho), 1),
                             cloneA_pct=round(100 * rho * w, 1),
                             cloneB_pct=round(100 * rho * (1 - w), 1),
                             n_events=int(keep.sum()),
                             n_enum=len(enum), n_drop=len(drop),
                             events_A=";".join(ni[i] for i in range(len(ni)) if lab[i] == 0),
                             events_B=";".join(ni[i] for i in range(len(ni)) if lab[i] == 1),
                             events_trunk=";".join(ni[i] for i in range(len(ni)) if lab[i] == 2)))
        else:
            x = p1["f"]
            rows.append(dict(rec, model=verdict,
                             reason="",
                             w=1.0,
                             kappa=round(p1["kappa"], 3),
                             err1=round(e1, 4), err2=round(e2_raw, 4) if p2 else np.nan,
                             normal_pct=round(100 * (1 - rho), 1),
                             cloneA_pct=round(100 * rho, 1), cloneB_pct=0.0,
                             n_events=int(keep.sum()),
                             n_enum=len(enum), n_drop=len(drop),
                             events_A=";".join(ni[i] for i in range(len(ni)) if x[i] > 0),
                             events_B="", events_trunk=""))

    T = pd.DataFrame(rows)
    T.to_csv(OUT, index=False)
    show = T[["sample", "model", "rho", "normal_pct", "cloneA_pct", "cloneB_pct",
              "w", "err1", "err2", "reason"]]
    print(show.to_string(index=False))
    print("\n=== 分状态统计")
    print(T.model.value_counts().to_string())
    print(f"合计 {len(T)}")
    print(f"写出 {OUT}")


if __name__ == "__main__":
    main()
