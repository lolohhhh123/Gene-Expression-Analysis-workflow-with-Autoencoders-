#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
09_rra_aggregate.py — 用 Robust Rank Aggregation (RRA) 聚合逐数据集排序

为什么用 RRA 而不是加权平均
--------------------------
1. 各数据集的基因数差异极大（751 ~ 22,878），简单平均或 top-K 交集都会引入长度偏倚；
   RRA 的概率模型**天然处理不同长度的列表**（Kolde et al., Bioinformatics 2012）。
2. 逆方差/样本量加权在样本量小时是**有偏的**：小样本的方差估计误差大，权重被系统性
   高估（J Clin Epidemiol 2022；Methods Ecol Evol 2017）。RRA 不依赖权重。
3. RRA 对少数噪声列表稳健——正是 n=6/8 这类数据集的问题；它给每个基因一个
   β 分数（即 p 值），可直接做 FDR。
4. 论文 S5 已经用过 RRA，属于**恢复既有方法**，不是新增方法学负担。

流程
----
  每个数据集的 importance 降序排名
    -> 每个基因在各列表中的归一化秩 r = rank/(len+1)
    -> β_i = min_j BetaCDF(r_(j); j, k-j+1)     （k = 该基因出现的列表数）
    -> BH 校正
    -> 数据集层面 bootstrap（有放回抽数据集）重复 RRA，统计 top-K 入选频率（稳定性）
    -> 可选：接 CLS 方向一致率

用法
----
    python3 09_rra_aggregate.py \
        --input importance_mapped path/to/converted_importance \
        --out results/09_rra --min_datasets 3 --bootstrap 100

    # 加 CLS 共向性
    python3 09_rra_aggregate.py --input ... --out ... \
        --cls_dir processed_clean
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

try:
    from scipy.stats import beta as _scipy_beta
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

import math


def _betacf(a, b, x):
    """正则化不完全 beta 的连分式（Numerical Recipes）。"""
    MAXIT, EPS, FPMIN = 300, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < EPS:
            break
    return h


def betainc(a, b, x):
    """正则化不完全 beta 函数 I_x(a,b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_cdf_vec(x, a_vec, b_vec):
    if HAS_SCIPY:
        return _scipy_beta.cdf(x, a_vec, b_vec)
    return np.array([betainc(float(ai), float(bi), float(xi))
                     for xi, ai, bi in zip(x, a_vec, b_vec)])

ORF = re.compile(r'^(FLJ|KIAA|C\d+ORF)')
UNIPROT = re.compile(r'^[OPQ][0-9][A-Z0-9]{3}[0-9]$')
LNC = re.compile(r'-(DT|AS\d*|IT\d*)$')


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return q


def load_lists(dirpaths, min_genes=100, pattern=''):
    """返回 {dataset: [gene1, gene2, ...]}（按 importance 降序）"""
    if isinstance(dirpaths, str):
        dirpaths = [dirpaths]
    lists, sizes = {}, {}
    for root in dirpaths:
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv'))):
            base = os.path.splitext(os.path.basename(f))[0]
            if pattern:
                m = re.search(pattern, base)
                if not m:
                    continue
                ds = m.group('ds')
            else:
                ds = re.sub(r'_DAE_Lin_importance.*$', '', base)
            if ds in lists:
                print('  %-14s 已存在（跳过）' % ds)
                continue
            df = pd.read_csv(f, encoding='utf-8-sig')
            gcol = 'gene' if 'gene' in df.columns else df.columns[0]
            vcol = 'importance' if 'importance' in df.columns else df.columns[1]
            d = df.groupby(gcol)[vcol].max().sort_values(ascending=False)
            if len(d) < min_genes:
                print('  %-14s 基因太少(%d)，跳过' % (ds, len(d)))
                continue
            lists[ds] = list(d.index.astype(str))
            sizes[ds] = int(df['n'].iloc[0]) if 'n' in df.columns else None
            print('  %-14s %6d 基因' % (ds, len(d)))
    return lists, sizes


def rra(lists, min_datasets=3):
    """Robust Rank Aggregation；返回 DataFrame(gene, k, beta, p)"""
    ranks = {}
    for ds, genes in lists.items():
        n = len(genes)
        for i, g in enumerate(genes):
            ranks.setdefault(g, []).append((i + 1) / (n + 1.0))
    rows = []
    for g, r in ranks.items():
        if len(r) < min_datasets:
            continue
        r = np.sort(np.asarray(r))
        k = len(r)
        vals = beta_cdf_vec(r, np.arange(1, k + 1), k - np.arange(1, k + 1) + 1)
        rows.append((g, k, float(vals.min())))
    T = pd.DataFrame(rows, columns=['gene', 'k', 'beta'])
    T['p'] = T['beta']
    T['q_bh'] = bh(T['p'].values)
    T = T.sort_values(['beta', 'k'], ascending=[True, False]).reset_index(drop=True)
    T['rank'] = np.arange(1, len(T) + 1)
    return T


def load_cls(cls_dirs):
    out, n_of = {}, {}
    dirs = [cls_dirs] if isinstance(cls_dirs, str) else (cls_dirs or [])
    for root in dirs:
        if not os.path.isdir(root):
            continue
        for ds in sorted(os.listdir(root)):
            d = os.path.join(root, ds)
            need = ['y.npy', 'genes.txt']
            if ds in out or not os.path.isdir(d) or not all(os.path.exists(os.path.join(d, f)) for f in need):
                continue
            y = np.load(os.path.join(d, 'y.npy')).astype(int)
            genes = [l.strip().upper() for l in open(os.path.join(d, 'genes.txt'))]
            if (y == 1).sum() < 2 or (y == 0).sum() < 2:
                continue
            if os.path.exists(os.path.join(d, 'cls.npy')):
                v = np.load(os.path.join(d, 'cls.npy'))
            elif os.path.exists(os.path.join(d, 'W.npy')):
                W = np.load(os.path.join(d, 'W.npy'))
                Z = np.load(os.path.join(d, 'Z.npy'))
                v = W @ (Z[y == 1].mean(0) - Z[y == 0].mean(0))
            else:
                continue
            out[ds] = dict(zip(genes, v))
            n_of[ds] = int(len(y))
    return out, n_of


def comp(genes):
    n = max(1, len(genes))
    return dict(orf=sum(1 for g in genes if ORF.match(g)) / n,
                uniprot=sum(1 for g in genes if UNIPROT.match(g)) / n,
                lnc=sum(1 for g in genes if LNC.search(g)) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pattern', default='',
                    help='从文件名提取数据集名的正则（须含命名组 ds）；默认按 <ds>_DAE_Lin_importance.csv 解析')
    ap.add_argument('--lodo', action='store_true',
                    help='额外做留一数据集分析（LODO），报告 top-200 Jaccard 稳定性')
    ap.add_argument('--min_datasets', type=int, default=3)
    ap.add_argument('--topk', type=int, default=500, help='稳定性统计用的 top-K')
    ap.add_argument('--bootstrap', type=int, default=100, help='数据集层面 bootstrap 次数（0=关闭）')
    ap.add_argument('--cls_dir', nargs='*', default=[])
    ap.add_argument('--min_concordance', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print('读入排序列表:')
    lists, sizes = load_lists(args.input, pattern=args.pattern)
    if len(lists) < 2:
        raise SystemExit('可用列表少于 2 个')

    print('\nRRA 聚合中（%d 个列表）...' % len(lists))
    T = rra(lists, args.min_datasets)
    print('基因数: %d ; q<0.05: %d ; q<0.01: %d'
          % (len(T), int((T['q_bh'] < 0.05).sum()), int((T['q_bh'] < 0.01).sum())))

    # ---- CLS 共向性
    extras = {}
    if args.cls_dir:
        cls, n_of = load_cls(args.cls_dir)
        print('载入 CLS: %d 个数据集' % len(cls))
        if cls:
            conc, ncl = [], []
            for g in T['gene']:
                v = [d[g] for d in cls.values() if g in d]
                if len(v) < 2:
                    conc.append(np.nan); ncl.append(len(v))
                else:
                    pos = sum(1 for x in v if x > 0)
                    conc.append(max(pos, len(v) - pos) / len(v)); ncl.append(len(v))
            T['cls_concordance'] = conc
            T['n_cls'] = ncl
            extras['median_cls_concordance'] = float(np.nanmedian(T['cls_concordance']))
            if args.min_concordance > 0:
                before = len(T)
                keep = (T['n_cls'] >= 2) & (T['cls_concordance'] >= args.min_concordance)
                T = T[keep].reset_index(drop=True)
                T['rank'] = np.arange(1, len(T) + 1)
                extras['filtered_out'] = int(before - len(T))
                print('共向性过滤 (c>=%.2f, n_cls>=2): 保留 %d / 去掉 %d'
                      % (args.min_concordance, len(T), before - len(T)))

    # ---- LODO：逐个去掉数据集，看 top-200 是否稳定
    if args.lodo and len(lists) >= 4:
        print('\nLODO（留一数据集）...')
        ref = set(T['gene'].head(200))
        vals, dropped = [], []
        for ds in sorted(lists):
            sub = {k: v for k, v in lists.items() if k != ds}
            Ts = rra(sub, max(2, args.min_datasets - 1))
            top = set(Ts['gene'].head(200))
            vals.append(len(ref & top) / max(1, len(ref | top)))
            dropped.append(ds)
            print('  去掉 %-12s -> top-200 Jaccard = %.3f' % (ds, vals[-1]))
        pd.DataFrame({'dropped': dropped, 'jaccard_top200': vals}).to_csv(
            os.path.join(args.out, 'lodo.csv'), index=False)
        extras['lodo_median_jaccard'] = float(np.median(vals))
        extras['lodo_min_jaccard'] = float(np.min(vals))
        print('  LODO 中位 %.3f ; 最小 %.3f' % (np.median(vals), np.min(vals)))

    # ---- 稳定性：数据集 bootstrap
    if args.bootstrap > 0 and len(lists) >= 5:
        names = list(lists)
        counts = {}
        for b in range(args.bootstrap):
            pick = rng.choice(len(names), len(names), replace=True)
            sub = {names[i]: lists[names[i]] for i in pick}
            Ts = rra(sub, max(2, args.min_datasets))
            for g in Ts['gene'].head(args.topk):
                counts[g] = counts.get(g, 0) + 1
            if (b + 1) % 20 == 0:
                print('  bootstrap %d/%d' % (b + 1, args.bootstrap))
        T['stability'] = [counts.get(g, 0) / args.bootstrap for g in T['gene']]
        print('稳定性: top-%d 中位入选频率 %.2f' % (args.topk, float(np.median(T['stability'].head(args.topk)))))
    else:
        T['stability'] = np.nan

    T.to_csv(os.path.join(args.out, 'rra_ranking.csv'), index=False)
    top = T.head(args.topk)
    top.to_csv(os.path.join(args.out, 'rra_top%d.csv' % args.topk), index=False)

    stats = dict(n_lists=len(lists), lists=sorted(lists), min_datasets=args.min_datasets,
                 n_genes=int(len(T)), n_q05=int((T['q_bh'] < 0.05).sum()),
                 n_q01=int((T['q_bh'] < 0.01).sum()),
                 top500_composition=comp(top['gene'].tolist()),
                 all_composition=comp(T['gene'].tolist()))
    stats.update(extras)
    with open(os.path.join(args.out, 'rra_stats.json'), 'w', encoding='utf-8') as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print('\ntop-500 ID 组成: ORF %.1f%% / UniProt %.1f%% / lncRNA %.1f%%'
          % (100 * stats['top500_composition']['orf'], 100 * stats['top500_composition']['uniprot'],
             100 * stats['top500_composition']['lnc']))
    print('\n前 15:', ', '.join(top['gene'].head(15).tolist()))
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
