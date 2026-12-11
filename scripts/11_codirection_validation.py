#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
11_codirection_validation.py — 检验"低效应但方向一致"的基因是否真实存在

要回答的问题
------------
1. 是否存在一类基因：**组间效应量很小**（传统 |log2FC| / p 值筛不掉），但**跨数据集
   方向高度一致**？
2. 这种一致性是不是低效应基因的技术噪声？（用标签置换做零分布）
3. 模型给出的 CLS 一致性，和观测效应的一致性是否吻合？（模型有没有凭空造信号）
4. 共向基因集与"传统 DE 基因集"重叠多少？

方法
----
  对每个数据集：Δ_g = mean(case) − mean(control)（X 已按基因 z-score，单位=SD）
  每个基因：c_g = 跨数据集方向一致率（n_g >= min_datasets）
  按 mean|Δ| 把基因分成四层（低效应 → 高效应），逐层比较 c_g 与**置换零分布**
  置换：每个数据集内部打乱标签，重算 Δ 与 c_g；重复 B 次，得到每层的零分布

判读
----
  - 若"最低效应层"的 c_g 显著高于零分布 → 低效应但方向一致的基因真实存在（支持你的假设）
  - 若各层 c_g 都贴着零分布 → 共向性只是噪声，不能作为发现
  - 若只有高效应层显著 → 共向性只是 DE 基因的另一种说法，没有独立价值

用法
----
    python3 11_codirection_validation.py --processed processed_cv \
        --out results/11_validation --n_perm 200
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---- t 分布双尾 p（用正则化不完全 beta，避免依赖 scipy）
import math


def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < EPS:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lb + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    return min(1.0, betainc(df / 2.0, 0.5, x))


def welch(X, y):
    a, b = X[y == 1], X[y == 0]
    n1, n0 = len(a), len(b)
    m1, m0 = a.mean(0), b.mean(0)
    v1, v0 = a.var(0, ddof=1), b.var(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.sqrt(v1 / n1 + v0 / n0)
        df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    # 两组方差都为 0 的基因：无法检验，置为缺失（后续 nan 会被跳过）
    bad = (~np.isfinite(se)) | (se <= 0) | (~np.isfinite(df))
    se = np.where(bad, np.nan, se)
    t = (m1 - m0) / se
    df = np.where(np.isfinite(df), df, 1.0)
    df = np.maximum(df, 1.0)
    return m1 - m0, t, df


def concord(E):
    s = np.sign(E)
    pos = np.nansum(s > 0, axis=1)
    neg = np.nansum(s < 0, axis=1)
    n = pos + neg
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.maximum(pos, neg) / n
    c[n < 2] = np.nan
    return c, n


def load_processed(root):
    out = {}
    for ds in sorted(os.listdir(root)):
        d = os.path.join(root, ds)
        need = ['X.npy', 'y.npy', 'genes.txt']
        if not os.path.isdir(d) or not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        X = np.load(os.path.join(d, 'X.npy'))
        y = np.load(os.path.join(d, 'y.npy')).astype(int)
        genes = [l.strip().upper() for l in open(os.path.join(d, 'genes.txt'))]
        if (y == 1).sum() < 2 or (y == 0).sum() < 2:
            continue
        cls = None
        if os.path.exists(os.path.join(d, 'cls.npy')):
            cls = np.load(os.path.join(d, 'cls.npy'))
        elif os.path.exists(os.path.join(d, 'W.npy')):
            W = np.load(os.path.join(d, 'W.npy'))
            Z = np.load(os.path.join(d, 'Z.npy'))
            cls = W @ (Z[y == 1].mean(0) - Z[y == 0].mean(0))
        out[ds] = dict(X=X, y=y, genes=genes, cls=cls)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min_datasets', type=int, default=3)
    ap.add_argument('--n_perm', type=int, default=200)
    ap.add_argument('--n_strata', type=int, default=4)
    ap.add_argument('--de_p', type=float, default=0.05)
    ap.add_argument('--de_effect', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = load_processed(args.processed)
    if len(data) < 3:
        raise SystemExit('可用数据集少于 3 个: %s' % args.processed)
    print('载入 %d 个数据集: %s' % (len(data), ', '.join(sorted(data))))

    names = sorted(data)
    gi = {}
    for ds in names:
        for g in data[ds]['genes']:
            gi.setdefault(g, len(gi))
    G, D = len(gi), len(names)
    E = np.full((G, D), np.nan)
    ECLS = np.full((G, D), np.nan)
    DE = np.zeros((G, D), dtype=bool)
    for j, ds in enumerate(names):
        d = data[ds]
        delta, t, df = welch(d['X'], d['y'])
        idx = np.array([gi[g] for g in d['genes']])
        E[idx, j] = delta
        if d['cls'] is not None:
            ECLS[idx, j] = d['cls']
        p = np.array([t_two_sided_p(float(ti), float(dfi)) for ti, dfi in zip(t, df)])
        DE[idx, j] = (p < args.de_p) & (np.abs(delta) > args.de_effect)

    c_obs, n_obs = concord(E)
    mag = np.nanmean(np.abs(E), axis=1)
    valid = (n_obs >= args.min_datasets) & np.isfinite(c_obs)
    print('基因总数 %d；有效（覆盖>=%d）%d' % (G, args.min_datasets, int(valid.sum())))

    # ---- 按 |Δ| 分层
    qs = np.nanquantile(mag[valid], np.linspace(0, 1, args.n_strata + 1)[1:-1])
    strata = np.digitize(mag, qs)
    strata[~valid] = -1

    # ---- 置换零分布
    print('置换 %d 次...' % args.n_perm)
    null = np.full((args.n_perm, args.n_strata), np.nan)
    for b in range(args.n_perm):
        Ep = np.full((G, D), np.nan)
        for j, ds in enumerate(names):
            d = data[ds]
            yp = rng.permutation(d['y'])
            Ep[np.array([gi[g] for g in d['genes']]), j] = \
                d['X'][yp == 1].mean(0) - d['X'][yp == 0].mean(0)
        cp, np_ = concord(Ep)
        for k in range(args.n_strata):
            m = (strata == k) & (np_ >= args.min_datasets)
            if m.any():
                null[b, k] = np.nanmean(cp[m])
        if (b + 1) % 50 == 0:
            print('  %d/%d' % (b + 1, args.n_perm))

    rows = []
    for k in range(args.n_strata):
        m = strata == k
        obs = float(np.nanmean(c_obs[m]))
        nl = null[:, k]
        nl = nl[np.isfinite(nl)]
        p = float((1 + (nl >= obs).sum()) / (1 + len(nl))) if len(nl) else np.nan
        rows.append(dict(stratum=k + 1, n_genes=int(m.sum()),
                         mean_abs_delta=float(np.nanmean(mag[m])),
                         observed_concordance=obs,
                         null_mean=float(np.nanmean(nl)), null_q95=float(np.nanpercentile(nl, 95)),
                         excess=obs - float(np.nanmean(nl)), p=p))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(args.out, 'strata_by_effect.csv'), index=False)
    print('\n=== 按 mean|Δ| 分层（低效应 → 高效应）===')
    print(S.round(4).to_string(index=False))

    # ---- CLS 一致性 vs 观测一致性
    c_cls, n_cls = concord(ECLS)
    both = valid & np.isfinite(c_cls) & (n_cls >= args.min_datasets)
    if both.sum() > 50:
        a, b2 = c_obs[both], c_cls[both]
        ra = np.asarray(pd.Series(a).rank().to_numpy(), dtype=float)
        rb = np.asarray(pd.Series(b2).rank().to_numpy(), dtype=float)
        ra = ra - ra.mean()
        rb = rb - rb.mean()
        rho = float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))
    else:
        rho = np.nan
    print('\nCLS 一致率 vs 观测一致率: Spearman = %.3f (n=%d)' % (rho, int(both.sum())))

    # ---- 与 DE 基因集重叠
    from math import comb

    def binom_two_sided(k, n):
        if n == 0:
            return 1.0
        m = min(k, n - k)
        return min(1.0, 2 * sum(comb(n, i) for i in range(0, m + 1)) / (2 ** n))

    p_sign = np.ones(G)
    for i in range(G):
        n = n_obs[i]
        if n >= 2 and np.isfinite(c_obs[i]):
            p_sign[i] = binom_two_sided(int(round(c_obs[i] * n)), int(n))
    order = np.argsort(p_sign)
    q_sign = np.empty(G)
    prev = 1.0
    for rank in range(G - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p_sign[i] * G / (rank + 1))
        q_sign[i] = prev

    de_n = DE.sum(axis=1)
    codir = valid & (q_sign < 0.05)
    de_set = de_n >= args.min_datasets
    both_set = codir & de_set
    only_codir = codir & ~de_set
    only_de = ~codir & de_set
    neither = ~codir & ~de_set
    jac = both_set.sum() / max(1, (codir | de_set).sum())
    print('\n=== 共向基因 vs 传统 DE 基因 ===')
    print('共向 (q_sign<0.05, 覆盖>=%d): %d ; DE (在>=%d 个数据集 p<%.2f 且 |Δ|>%.1f): %d'
          % (args.min_datasets, int(codir.sum()), args.min_datasets, args.de_p,
             args.de_effect, int(de_set.sum())))
    print('两者都有: %d ; 只有共向: %d ; 只有 DE: %d ; 都没有: %d ; Jaccard = %.3f'
          % (int(both_set.sum()), int(only_codir.sum()), int(only_de.sum()), int(neither.sum()), jac))

    out = pd.DataFrame({
        'gene': list(gi.keys()),
        'n_ds': n_obs, 'concordance_delta': c_obs, 'p_sign': p_sign, 'q_sign': q_sign,
        'n_cls': n_cls, 'concordance_cls': c_cls,
        'mean_abs_delta': mag, 'n_de': de_n, 'stratum': strata,
        'codirectional': codir, 'de': de_set,
    })
    out.to_csv(os.path.join(args.out, 'gene_level.csv'), index=False)

    summary = dict(n_datasets=len(names), datasets=names, n_genes=int(G),
                   n_valid=int(valid.sum()), n_perm=args.n_perm,
                   strata=S.to_dict(orient='records'),
                   cls_vs_delta_spearman=rho,
                   n_codirectional=int(codir.sum()), n_de=int(de_set.sum()),
                   n_sign_q05=int((q_sign < 0.05).sum()),
                   n_both=int(both_set.sum()), n_only_codir=int(only_codir.sum()),
                   n_only_de=int(only_de.sum()), jaccard=float(jac))
    with open(os.path.join(args.out, 'validation_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
