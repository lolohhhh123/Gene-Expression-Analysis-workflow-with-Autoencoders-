#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
31_cls_ad_vs_aging.py — 在 CLS 空间比较 AD 方向与衰老方向

为什么这样做
------------
importance = Σ|W_gj|·RF_j 是**无方向**的模型层面量，比较它只能说明"模型关注哪些基因"。
本文的核心是 CLS：

    CLS(g) = W_g · (mean Z[case] − mean Z[control])

它**有符号**，可解释为"该基因在两组的预测表达变化方向"。所以
  · AD 数据集      -> CLS_AD(g)      AD 方向
  · 衰老数据集      -> CLS_aging(g)   年龄方向
两者的比较才是"AD 信号是否只是衰老"的正确问法。

分析内容
--------
1. 逐数据集算 CLS，按器官分组（liver / heart / spleen），组内取平均
2. AD 与各器官的 **符号一致率** 与 **相关**（附置换零模型）
3. 基因分类：同向共有 / AD 特异 / 反向（代偿候选）

用法
----
    python3 31_cls_ad_vs_aging.py \
        --human results/processed_cv --mouse processed_mice \
        --out results/31_cls_ad_vs_aging --perms 1000
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

# 12 类器官衰老数据集的分组
TISSUE = {
    'heart': ['GDS2972', 'GSE9902', 'GSE11291', 'GSE120290', 'GSE12480', 'GSE86882'],
    'liver': ['GSE15129', 'GSE20425', 'GSE20426', 'GSE55272', 'GSE79182',
              'GSE81052', 'GSE84495', 'GSE93903'],
    'spleen': ['GSE112390', 'GSE233231', 'GSE40156', 'GSE73450'],
}


def compute_cls(d, center=True):
    """返回 Series(gene -> signed CLS)。

    优先读已保存的 cls.npy（processed_cv 里有），否则由 W/Z/y 现算。
    center=True 时按数据集中位数去偏移：不同数据集的 CLS 存在整体的正负偏移，
    不去掉的话符号一致率会被偏移主导而不是基因特异的方向。
    """
    genes = [g for g in open(os.path.join(d, 'genes.txt')).read().split('\n') if g]
    f_cls = os.path.join(d, 'cls.npy')
    if os.path.exists(f_cls):
        cls = np.load(f_cls).ravel()
        if len(cls) != len(genes):
            raise ValueError('%s: cls %d 与 genes %d 不匹配' % (d, len(cls), len(genes)))
    else:
        W = np.load(os.path.join(d, 'W.npy'))
        Z = np.load(os.path.join(d, 'Z.npy'))
        y = np.load(os.path.join(d, 'y.npy')).astype(int)
        if W.shape[0] != len(genes):
            raise ValueError('%s: W %s 与 genes %d 不匹配' % (d, W.shape, len(genes)))
        dz = Z[y == 1].mean(0) - Z[y == 0].mean(0)
        cls = W @ dz
    cls = np.asarray(cls, dtype=float)
    if center:
        cls = cls - np.median(cls)
    s = pd.Series(cls, index=[g.upper() for g in genes])
    return s[~s.index.duplicated()]


def load_group(root, center=True):
    """返回 {dataset: Series(gene -> CLS)}"""
    per = {}
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        if not os.path.isdir(d):
            continue
        if not os.path.exists(os.path.join(d, 'genes.txt')):
            continue
        has_cls = os.path.exists(os.path.join(d, 'cls.npy'))
        has_wz = all(os.path.exists(os.path.join(d, n)) for n in ('W.npy', 'Z.npy', 'y.npy'))
        if not (has_cls or has_wz):
            continue
        try:
            per[os.path.basename(d)] = compute_cls(d, center=center)
        except Exception as e:
            print('  跳过 %-12s %s' % (os.path.basename(d), e))
    return per


def agg(per, min_frac=0.5):
    """跨数据集平均 CLS（要求覆盖 >= min_frac 的数据集）"""
    if not per:
        return pd.Series(dtype=float)
    names = sorted(per)
    idx = sorted(set().union(*[set(s.index) for s in per.values()]))
    M = np.full((len(idx), len(names)), np.nan)
    pos = {g: i for i, g in enumerate(idx)}
    for j, ds in enumerate(names):
        s = per[ds]
        M[[pos[g] for g in s.index], j] = s.values
    cnt = np.sum(~np.isnan(M), axis=1)
    with np.errstate(invalid='ignore'):
        avg = np.nansum(M, axis=1) / np.maximum(cnt, 1)
    avg[cnt < max(2, int(np.ceil(min_frac * len(names))))] = np.nan
    return pd.Series(avg, index=idx).dropna()


def compare(a, b, rng, perms, min_common=500):
    """符号一致率、相关、置换零模型"""
    common = a.index.intersection(b.index)
    if len(common) < min_common:
        return None
    x, y = a.loc[common].values, b.loc[common].values
    sign = float(np.mean(np.sign(x) == np.sign(y)))
    pear = float(np.corrcoef(x, y)[0, 1])
    # 手写 Spearman，避免依赖 scipy
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    spear = float(np.corrcoef(rx, ry)[0, 1])
    null = np.empty(perms)
    for i in range(perms):
        null[i] = np.mean(np.sign(x) == np.sign(rng.permutation(y)))
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    z = (sign - mu) / sd if sd > 0 else np.nan
    p = (1 + int((null >= sign).sum())) / (perms + 1)
    return dict(n_common=len(common), sign_concordance=round(sign, 4),
                null_sign_mean=round(mu, 4), null_sign_sd=round(sd, 4),
                z=round(z, 3) if np.isfinite(z) else np.nan, p_perm=round(p, 4),
                pearson=round(pear, 4), spearman=round(spear, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--human', required=True)
    ap.add_argument('--mouse', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--perms', type=int, default=1000)
    ap.add_argument('--min_frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--no_center', action='store_true',
                    help='不按数据集中位数去偏移（默认会去）')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print('读取人类 AD 模型...')
    hum = load_group(args.human, center=not args.no_center)
    print('  %d 个数据集' % len(hum))
    print('读取小鼠衰老模型...')
    mou = load_group(args.mouse, center=not args.no_center)
    print('  %d 个数据集' % len(mou))

    cls_ad = agg(hum, args.min_frac)
    print('\nAD 合并 CLS: %d 个基因' % len(cls_ad))

    groups = {}
    for tissue, names in TISSUE.items():
        sub = {k: v for k, v in mou.items() if k in names}
        if sub:
            groups[tissue] = agg(sub, args.min_frac)
            print('%-8s %d 个数据集 -> %d 个基因' % (tissue, len(sub), len(groups[tissue])))
    rest = {k: v for k, v in mou.items() if k not in sum(TISSUE.values(), [])}
    if rest:
        groups['other'] = agg(rest, args.min_frac)
        print('%-8s %d 个数据集 -> %d 个基因' % ('other', len(rest), len(groups['other'])))

    # 1) AD vs 各器官
    rows = []
    for tissue, s in groups.items():
        r = compare(cls_ad, s, rng, args.perms)
        if r:
            r.update(pair='AD_vs_%s' % tissue)
            rows.append(r)
            print('\nAD vs %-6s 共同 %-6d 符号一致 %.3f (零模型 %.3f, z=%.2f, p=%.4f)  r=%.3f'
                  % (tissue, r['n_common'], r['sign_concordance'], r['null_sign_mean'],
                     r['z'], r['p_perm'], r['pearson']))

    # 2) 器官之间（对照）
    keys = list(groups)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            r = compare(groups[keys[i]], groups[keys[j]], rng, args.perms)
            if r:
                r.update(pair='%s_vs_%s' % (keys[i], keys[j]))
                rows.append(r)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'cls_comparison.csv'),
                              index=False, encoding='utf-8-sig')

    # 3) 基因分类（需要 AD + 至少一个器官）
    if groups:
        df = pd.DataFrame({'cls_ad': cls_ad})
        for t, s in groups.items():
            df['cls_%s' % t] = s.reindex(df.index)
        df = df.dropna()
        if len(df):
            cls_cols = [c for c in df.columns if c.startswith('cls_') and c != 'cls_ad']
            q_ad = df['cls_ad'].abs().quantile(0.9)
            q_ag = df[cls_cols].abs().max(axis=1).quantile(0.9)
            big_ad = df['cls_ad'].abs() >= q_ad
            big_ag = df[cls_cols].abs().max(axis=1) >= q_ag
            same_sign = np.sign(df['cls_ad']) == np.sign(df[cls_cols].mean(axis=1))
            df['class'] = np.select(
                [big_ad & ~big_ag, big_ad & big_ag & same_sign, big_ad & big_ag & ~same_sign],
                ['AD_specific', 'shared_same_direction', 'opposite_direction'],
                default='other')
            df.sort_values('cls_ad', ascending=False) \
              .to_csv(os.path.join(args.out, 'cls_by_gene.csv'), encoding='utf-8-sig')
            vc = df['class'].value_counts()
            print('\n基因分类:', dict(vc))
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(n_human=len(hum), n_mouse=len(mou),
                       n_ad_genes=int(len(cls_ad)),
                       groups={k: int(len(v)) for k, v in groups.items()},
                       comparisons=rows), fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)


if __name__ == '__main__':
    sys.exit(main())
