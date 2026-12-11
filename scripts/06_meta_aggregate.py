#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_meta_aggregate.py — 跨数据集共向性的正确统计（逐数据集估计 → 符号检验聚合）

为什么不用逆方差元分析
----------------------
模型在同一批样本上训练，CLS 是**样本内**估计；用 bootstrap 估计 SE 会严重低估不确定性
（实测 19,350/19,551 个基因"显著"，Z 高达 157）。跨数据集只有 10–15 个单位，
逆方差加权不成立。正确、稳健的做法是**符号检验**：

    对每个基因 g，在 n_g 个数据集中有 k_g 个方向为正
    H0: 方向在数据集间随机（k ~ Binomial(n_g, 0.5)）
    p_g = 二项检验（双尾），BH 校正后报告

另外做**分组比较**：被优先的基因（top-K by |CLS|）是否比全基因组更同向？
用置换检验（不依赖 scipy）。

用法
----
    # 全部数据集
    python3 06_meta_aggregate.py --processed path/to/processed \
        --out results/06_meta

    # 只看"信号一致"的子集（敏感性分析）
    python3 06_meta_aggregate.py --processed path/to/processed \
        --out results/06_meta_subset \
        --datasets GSE122063,GSE15222,GSE193391
"""
import argparse
import json
import math
import os
import sys
from math import comb

import numpy as np
import pandas as pd


def binom_two_sided(k, n):
    """精确双尾符号检验。"""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(comb(n, i) for i in range(0, m + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


def bh(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = p[i] * n / (rank + 1)
        prev = min(prev, val)
        q[i] = prev
    return q


def load_cls(root, names=None):
    out = {}
    for ds in sorted(os.listdir(root)):
        if names and ds not in names:
            continue
        d = os.path.join(root, ds)
        need = ['y.npy', 'genes.txt']
        if not os.path.isdir(d) or not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        y = np.load(os.path.join(d, 'y.npy')).astype(int)
        genes = [l.strip().upper() for l in open(os.path.join(d, 'genes.txt'))]
        if (y == 1).sum() < 3 or (y == 0).sum() < 3:
            continue
        if os.path.exists(os.path.join(d, 'cls.npy')):
            cls = np.load(os.path.join(d, 'cls.npy'))
        elif os.path.exists(os.path.join(d, 'W.npy')):
            _W = np.load(os.path.join(d, 'W.npy'))
            _Z = np.load(os.path.join(d, 'Z.npy'))
            cls = _W @ (_Z[y == 1].mean(0) - _Z[y == 0].mean(0))
        else:
            continue
        out[ds] = dict(zip(genes, cls))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', default='processed_clean')
    ap.add_argument('--out', default='results/06_meta')
    ap.add_argument('--datasets', default='', help='逗号分隔；留空=全部')
    ap.add_argument('--min_datasets', type=int, default=5)
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--n_perm', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    cls = load_cls(args.processed, names)
    if len(cls) < 2:
        print('可用数据集不足:', args.processed); return 1
    print('数据集 %d 个: %s' % (len(cls), ', '.join(sorted(cls))))

    # ---- 逐基因符号检验
    genes = set()
    for d in cls.values():
        genes |= set(d)
    rows = []
    for g in genes:
        v = np.array([d[g] for d in cls.values() if g in d])
        n = len(v)
        if n < args.min_datasets:
            continue
        k = int(max((v > 0).sum(), (v < 0).sum()))
        rows.append(dict(gene=g, n_ds=n, k=k, concordance=k / n,
                         median_effect=float(np.median(v)),
                         mean_abs=float(np.mean(np.abs(v))),
                         p_sign=binom_two_sided(k, n)))
    T = pd.DataFrame(rows)
    if T.empty:
        print('没有基因满足 --min_datasets=%d' % args.min_datasets); return 1
    T['q_bh'] = bh(T['p_sign'])
    T = T.sort_values(['p_sign', 'mean_abs'], ascending=[True, False])
    T.to_csv(os.path.join(args.out, 'sign_test_per_gene.csv'), index=False)

    n_sig_raw = int((T['p_sign'] < 0.05).sum())
    n_sig_bh = int((T['q_bh'] < 0.05).sum())
    print('\n基因数（覆盖>=%d）: %d' % (args.min_datasets, len(T)))
    print('符号检验 p<0.05: %d（随机期望 %.0f）; BH q<0.05: %d'
          % (n_sig_raw, 0.05 * len(T), n_sig_bh))
    print('方向一致率 c: 中位 %.3f ; c==1 占 %.1f%% ; c>=0.8 占 %.1f%%'
          % (T['concordance'].median(), 100 * (T['concordance'] == 1).mean(),
             100 * (T['concordance'] >= 0.8).mean()))

    # ---- 分组比较：被优先的基因是否更同向（置换检验）
    T = T.sort_values('mean_abs', ascending=False)
    K = min(args.topk, len(T) // 2)
    top_c = T['concordance'].values[:K]
    rest_c = T['concordance'].values[K:]
    obs_diff = float(top_c.mean() - rest_c.mean())
    perm = np.empty(args.n_perm)
    for i in range(args.n_perm):
        idx = rng.permutation(len(T))
        perm[i] = T['concordance'].values[idx[:K]].mean() - T['concordance'].values[idx[K:]].mean()
    p_perm = float((1 + (perm >= obs_diff).sum()) / (1 + args.n_perm))
    print('\n分组比较（top-%d by |CLS| vs 其余）:' % K)
    print('  top-%d 平均 c = %.4f ; 其余 = %.4f ; 差值 = %+.4f ; 置换 p = %.4f'
          % (K, top_c.mean(), rest_c.mean(), obs_diff, p_perm))

    # ---- 共享 top-K 的逐对一致率
    def topk(d, k):
        return {g for g, _ in sorted(d.items(), key=lambda kv: -abs(kv[1]))[:k]}

    import itertools
    rows2 = []
    for k in (200, 500, 1000):
        tot = con = pairs = 0
        for a, b in itertools.combinations(sorted(cls), 2):
            sa, sb = topk(cls[a], k), topk(cls[b], k)
            shared = sa & sb
            if len(shared) < 10:
                continue
            agree = sum(1 for g in shared if np.sign(cls[a][g]) == np.sign(cls[b][g]))
            tot += len(shared); con += agree; pairs += 1
        if tot:
            frac = con / tot
            z = (frac - 0.5) / 0.5 * math.sqrt(tot)
            p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
            rows2.append(dict(k=k, n_pairs=pairs, n_shared=tot,
                              concordance=frac, p=p))
    P = pd.DataFrame(rows2)
    if not P.empty:
        P.to_csv(os.path.join(args.out, 'pairwise_topk_concordance.csv'), index=False)
        print('\n共享 top-K 的符号一致率:')
        print(P.round(4).to_string(index=False))

    summary = dict(datasets=sorted(cls), n_datasets=len(cls), min_datasets=args.min_datasets,
                   n_genes=int(len(T)), n_sign_p05=n_sig_raw,
                   expected_p05=0.05 * len(T), n_bh_sig=n_sig_bh,
                   median_concordance=float(T['concordance'].median()),
                   frac_c_eq_1=float((T['concordance'] == 1).mean()),
                   topk=K, top_mean_c=float(top_c.mean()), rest_mean_c=float(rest_c.mean()),
                   diff=obs_diff, perm_p=p_perm)
    with open(os.path.join(args.out, 'meta_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
