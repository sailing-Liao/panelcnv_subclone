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
    return {0: frozenset("A"), 1: frozenset("B"), 2: frozenset("AB")}[label]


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
def fit_k1(g, kappas=None):
    """g = κ·x, x∈{0,1}：对每个 κ 把事件判为存在/缺失"""
    if kappas is None:
        a = np.abs(g[np.isfinite(g)])
        a = a[a > 0]
        if len(a) == 0:
            return (np.inf, None)
        # 自适应：κ 覆盖 0.3~1.5 倍的分位数尺度
        q = np.percentile(a, [50, 75, 90, 100])
        kappas = np.unique(np.concatenate([np.arange(0.6, 1.61, 0.02),
                                           np.linspace(max(q[0], 0.05), q[3], 40)]))
    best = (np.inf, None)
    for k in kappas:
        x = (np.abs(g - k) < np.abs(g)).astype(float)
        if x.sum() < 2:
            continue
        use = np.where(x > 0)[0]
        kk = float(np.dot(x[use], g[use]) / np.dot(x[use], x[use]))
        err = float(np.mean((g - kk * x) ** 2))
        if err < best[0]:
            best = (err, dict(kappa=kk, x=x.copy()))
    return best


def fit_k2(g, names, cooc, mutex, strong, mid, weak, lam=0.002):
    """g = κ·f, f∈{0, w, 1-w, 1}"""
    n = len(g)
    best = (np.inf, None)
    for assign in itertools.product([0, 1, 2], repeat=len(mid)):
        lab = np.full(n, -1)
        for i in strong:
            lab[i] = 2
        for i, a in zip(mid, assign):
            lab[i] = a
        ps = prior_score(lab, names, cooc, mutex)
        for w in np.arange(0.05, 0.96, 0.02):
            f = np.zeros(n)
            for i in range(n):
                if lab[i] == 2:
                    f[i] = 1.0
                elif lab[i] == 0:
                    f[i] = w
                elif lab[i] == 1:
                    f[i] = 1 - w
            u = np.where(f > 0)[0]
            if len(u) < 3:
                continue
            x = f[u]
            y = g[u]
            k = float(np.dot(x, y) / np.dot(x, x))
            if k <= 0:
                continue
            # 与 K=1 用同一组观测：全部保留事件，absent 的预测值为 0
            pred_all = k * f
            err_raw = float(np.mean((g - pred_all) ** 2))
            err = err_raw - lam * ps
            if err < best[0]:
                best = (err, dict(kappa=k, w=float(w), lab=lab.copy(), err_raw=err_raw))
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
                             n_events=0, events_A="", events_B="", events_trunk=""))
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

        # se 参与剪枝（不再只用 0.6·max 与 0.08）
        mx = np.max(np.abs(gi))
        strong = [i for i in range(len(gi)) if abs(gi[i]) > 0.6 * mx and abs(gi[i]) > 2 * sei[i]]
        weak = [i for i in range(len(gi)) if abs(gi[i]) < max(2 * sei[i], 0.08)]
        mid = [i for i in range(len(gi)) if i not in strong and i not in weak]
        if len(mid) > MAX_ENUM:
            keepm = sorted(mid, key=lambda i: -abs(gi[i]))[:MAX_ENUM]
            weak += [i for i in mid if i not in keepm]
            mid = keepm

        e1, p1 = fit_k1(gi)
        e2, p2 = fit_k2(gi, ni, cooc, mutex, strong, mid, weak)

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
            verdict = "数据支持 K=1（无显著事件）"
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
                             events_A=";".join(ni[i] for i in range(len(ni)) if lab[i] == 0),
                             events_B=";".join(ni[i] for i in range(len(ni)) if lab[i] == 1),
                             events_trunk=";".join(ni[i] for i in range(len(ni)) if lab[i] == 2)))
        else:
            x = p1["x"]
            rows.append(dict(rec, model=verdict,
                             reason="",
                             w=1.0,
                             kappa=round(p1["kappa"], 3),
                             err1=round(e1, 4), err2=round(e2_raw, 4) if p2 else np.nan,
                             normal_pct=round(100 * (1 - rho), 1),
                             cloneA_pct=round(100 * rho, 1), cloneB_pct=0.0,
                             n_events=int(keep.sum()),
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
