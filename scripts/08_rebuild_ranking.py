#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
08_rebuild_ranking.py — 重建跨数据集排序（样本量加权 + CLS 共向性过滤）

设计原则
--------
人类样本稀缺，只要满足最小样本要求（默认 n>=6、每类>=3）就应保留；但保留不等于
等权。这里做两件事，让"保留小数据集"在统计上站得住：

  1. **按样本量加权**：每个数据集贡献 (n_d)^alpha，alpha 由 --weight 控制
     （equal=0, sqrt_n=0.5 默认, n=1）。小数据集仍然进入分析，但不会主导排序。
  2. **CLS 共向性过滤**（可选）：给出 --cls_dir 后，读取逐数据集的 CLS，
     计算每个基因在各数据集中的方向一致率 c_g；--min_concordance 可以要求
     c_g >= 阈值才进入最终排序。这正是"没有共向性就被筛走"的实现。

输入
----
  --input  一个或多个目录，每个目录放 <dataset>_DAE_Lin_importance.csv
           同名数据集以**先出现**的为准（把修好的放前面）
  --cls_dir 可选，processed_clean 之类的目录（含 W.npy/Z.npy/y.npy/genes.txt）

用法
----
    python3 08_rebuild_ranking.py \
        --input importance_mapped path/to/converted_importance \
        --out results/08_ranking --min_datasets 3 --weight sqrt_n

    # 加入共向性过滤
    python3 08_rebuild_ranking.py \
        --input importance_mapped path/to/converted_importance \
        --cls_dir processed_clean --min_concordance 0.7 \
        --out results/08_ranking_cls --min_datasets 3
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ORF = re.compile(r'^(FLJ|KIAA|C\d+ORF)')
UNIPROT = re.compile(r'^[OPQ][0-9][A-Z0-9]{3}[0-9]$')
LNC = re.compile(r'-(DT|AS\d*|IT\d*)$')
ALPHA = {'equal': 0.0, 'sqrt_n': 0.5, 'n': 1.0}


def load_importance(dirpaths, min_datasets=1, rule='max'):
    """返回 {dataset: {gene: importance}}, {dataset: n}"""
    if isinstance(dirpaths, str):
        dirpaths = [dirpaths]
    imp, sizes = {}, {}
    for dirpath in dirpaths:
        if not os.path.isdir(dirpath):
            raise SystemExit('目录不存在: %s' % dirpath)
        files = sorted(glob.glob(os.path.join(dirpath, '*.csv')))
        if not files:
            raise SystemExit('目录里没有 csv: %s' % dirpath)
        for f in files:
            ds = re.sub(r'_DAE_Lin_importance.*$', '', os.path.splitext(os.path.basename(f))[0])
            if ds in imp:
                print('  %-14s 已存在（跳过）' % ds)
                continue
            df = pd.read_csv(f, encoding='utf-8-sig')
            gcol = 'gene' if 'gene' in df.columns else df.columns[0]
            vcol = 'importance' if 'importance' in df.columns else df.columns[1]
            d = df.groupby(gcol)[vcol].max() if rule == 'max' else df.groupby(gcol)[vcol].mean()
            imp[ds] = d
            sizes[ds] = int(df.get('n', pd.Series([np.nan])).iloc[0]) if 'n' in df.columns else None
            print('  %-14s %6d 基因' % (ds, len(d)))
    return imp, sizes


def zscore(s):
    v = s.to_numpy(dtype=float)
    pos = v[v > 0]
    off = pos.min() * 0.01 if len(pos) else 1e-6
    lg = np.log(v + off)
    sd = lg.std()
    return pd.Series((lg - lg.mean()) / sd if sd > 0 else np.zeros_like(lg), index=s.index)


def load_cls(cls_dir):
    """{dataset: {gene: cls_value}}"""
    out, n_of = {}, {}
    if not cls_dir:
        return out, n_of
    dirs = [cls_dir] if isinstance(cls_dir, str) else cls_dir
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
    ap.add_argument('--input', required=True, nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cls_dir', default='', nargs='*', help='可选：含 W/Z/y/genes 的目录')
    ap.add_argument('--min_datasets', type=int, default=3)
    ap.add_argument('--min_concordance', type=float, default=0.0,
                    help='要求 CLS 方向一致率 >= 该值（0 = 不过滤）')
    ap.add_argument('--weight', default='sqrt_n', choices=['equal', 'sqrt_n', 'n'])
    ap.add_argument('--rule', default='max', choices=['max', 'mean'])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print('聚合目录:', args.input)
    imp, sizes = load_importance(args.input, args.min_datasets, args.rule)
    if not imp:
        raise SystemExit('没有读到任何重要性文件')

    # 样本量：优先用文件里的 n，否则回落到已保存的 meta
    fallback = {}
    for root in args.input:
        for name in ('retrain_meta.csv', 'run_meta.csv'):
            p = os.path.join(root, name)
            if os.path.exists(p):
                m = pd.read_csv(p)
                for _, r in m.iterrows():
                    fallback.setdefault(r['dataset'], int(r.get('n', 0)))
    for ds in imp:
        if sizes.get(ds) in (None, 0) and ds in fallback:
            sizes[ds] = fallback[ds]
    alpha = ALPHA[args.weight]
    w = {}
    for ds in imp:
        n = sizes.get(ds) or 20          # 拿不到样本量时按 20 处理
        w[ds] = float(n) ** alpha
    tot = sum(w.values())
    print('\n权重 (%s): ' % args.weight + ', '.join('%s=%.2f' % (k, v) for k, v in sorted(w.items()))[:300])

    # 基因 -> 加权 z
    genes = set()
    for d in imp.values():
        genes |= set(d.index)
    zs = {ds: zscore(d) for ds, d in imp.items()}
    rows = []
    for g in genes:
        num = den = 0.0
        k = 0
        for ds, z in zs.items():
            if g in z.index:
                num += w[ds] * z.loc[g]
                den += w[ds]
                k += 1
        if k < args.min_datasets or den == 0:
            continue
        rows.append((g, num / den, k))
    T = pd.DataFrame(rows, columns=['gene', 'mean_z', 'n_ds']).sort_values('mean_z', ascending=False)

    # CLS 共向性
    stats_extra = {}
    if args.cls_dir:
        cls, n_of = load_cls(args.cls_dir)
        for ds, n in n_of.items():
            sizes[ds] = n
            w[ds] = float(n) ** alpha
        tot = sum(w.values())
        print('载入 CLS: %d 个数据集 (%s)' % (len(cls), ', '.join(sorted(cls))[:200]))
        print('按 CLS 目录补全样本量后重新加权:', ', '.join(
            '%s=%.1f' % (k, v) for k, v in sorted(w.items()))[:300])
        if cls:
            conc = []
            for g in T['gene']:
                v = [d[g] for d in cls.values() if g in d]
                if len(v) < 2:
                    conc.append((np.nan, len(v)))
                else:
                    pos = sum(1 for x in v if x > 0)
                    conc.append((max(pos, len(v) - pos) / len(v), len(v)))
            T['cls_concordance'] = [c[0] for c in conc]
            T['n_cls'] = [c[1] for c in conc]
            ok = T['cls_concordance'].notna()
            stats_extra['cls_datasets'] = sorted(cls)
            stats_extra['median_cls_concordance'] = float(T.loc[ok, 'cls_concordance'].median()) if ok.any() else None
            if args.min_concordance > 0:
                before = len(T)
                has_cls = T['n_cls'] >= 2
                keep = has_cls & (T['cls_concordance'] >= args.min_concordance)
                T = T[keep]
                stats_extra['filtered_out'] = int(before - len(T))
                stats_extra['dropped_no_cls'] = int((~has_cls).sum())
                print('共向性过滤 (c>=%.2f 且至少 2 个 CLS 数据集): 保留 %d / 去掉 %d'
                      '（其中无 CLS 证据 %d）'
                      % (args.min_concordance, len(T), before - len(T), (~has_cls).sum()))

    T = T.reset_index(drop=True)
    T['rank'] = np.arange(1, len(T) + 1)
    T.to_csv(os.path.join(args.out, 'ranking.csv'), index=False)
    top = T.head(500)
    top.to_csv(os.path.join(args.out, 'top500.csv'), index=False)

    stats = dict(n_datasets=len(imp), datasets=sorted(imp), weight=args.weight,
                 n_genes=int(len(T)), min_datasets=args.min_datasets,
                 coverage_median=float(T['n_ds'].median()), coverage_max=int(T['n_ds'].max()),
                 top500_composition=comp(top['gene'].tolist()),
                 all_composition=comp(T['gene'].tolist()))
    stats.update(stats_extra)
    with open(os.path.join(args.out, 'rebuild_stats.json'), 'w', encoding='utf-8') as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print('\n基因数: %d（覆盖>=%d, 权重=%s）' % (len(T), args.min_datasets, args.weight))
    print('覆盖度: 中位 %d, 最大 %d' % (T['n_ds'].median(), T['n_ds'].max()))
    print('top-500 ID 组成: ORF %.1f%% / UniProt %.1f%% / lncRNA %.1f%%'
          % (100 * stats['top500_composition']['orf'], 100 * stats['top500_composition']['uniprot'],
             100 * stats['top500_composition']['lnc']))
    print('\n前 15:', ', '.join(top['gene'].head(15).tolist()))
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
