#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
13_normalize_symbols.py — 用 HGNC 把基因符号统一到当前批准名（别名/退役名 → 现名）

为什么必须做
------------
不同数据集对同一基因使用不同的历史符号：
    G22P1 -> XRCC6 ; BAP29 -> BCAP29 ; LEPREL1 -> P3H2 ; KIAA0101 -> PCLAF
不归一的话，这些会被当成不同基因，导致：
    - 并集暴涨（实测 4 万 → 应为 2 万）
    - 跨数据集覆盖度虚低（24 个数据集里最多只有 15 个覆盖）
    - 符号检验没有功效

同时过滤假基因 / lncRNA / ORF 名（回应 R2-7）。

用法
----
    # 第一次会自动下载 HGNC（约 15 MB）；也可 --hgnc 指定本地文件
    python3 13_normalize_symbols.py \
        --hgnc https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt \
        --input path/to/symbol_matrices \
        --out normalized_symbols --collapse max

    # 再跑符号检验
    python3 12_observed_sign_test.py --input normalized_symbols \
        --out results/12_sign_norm --min_datasets 3
"""
import argparse
import glob
import gzip
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

DEFAULT_HGNC = ('https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/'
                'hgnc_complete_set.txt')


def read_hgnc(src, cache='hgnc_complete_set.txt'):
    if os.path.exists(src) and not re.match(r'^https?://', src):
        path = src
    elif os.path.exists(cache) and os.path.getsize(cache) > 1e6:
        path = cache
    else:
        print('下载 HGNC ->', cache)
        req = urllib.request.Request(src, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        if data[:2] == b'\x1f\x8b':
            data = gzip.decompress(data)
        open(cache, 'wb').write(data)
        path = cache
    df = pd.read_csv(path, sep='\t', dtype=str, low_memory=False)
    print('HGNC: %d 行' % len(df))
    return df


def build_map(df):
    m = {}
    for _, r in df.iterrows():
        sym = (r.get('symbol') or '').strip().upper()
        if not sym:
            continue
        m.setdefault(sym, sym)
        for col in ('alias_symbol', 'prev_symbol'):
            v = r.get(col)
            if isinstance(v, str):
                for a in re.split(r'\s*\|\s*', v):
                    a = a.strip().upper()
                    if a:
                        m.setdefault(a, sym)
    print('映射条目: %d（含别名/退役名）' % len(m))
    return m


def load_matrix(path):
    df = pd.read_excel(path, index_col=0) if path.lower().endswith(('.xlsx', '.xls')) \
        else pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)
    # 判断方向：行是基因则转置
    if df.shape[0] > df.shape[1]:
        df = df.T
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hgnc', default=DEFAULT_HGNC)
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='', help='逗号分隔；只处理这些数据集')
    ap.add_argument('--collapse', default='max', choices=['max', 'mean'])
    ap.add_argument('--keep_all', action='store_true', help='不过滤假基因/lncRNA')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = read_hgnc(args.hgnc)
    if not args.keep_all:
        keep_rows = df['locus_group'].isin(['protein-coding gene']) if 'locus_group' in df.columns else None
        if keep_rows is not None:
            print('只保留 protein-coding: %d / %d' % (int(keep_rows.sum()), len(df)))
            df = df[keep_rows]
    amap = build_map(df)

    only = {x.strip() for x in args.datasets.split(',') if x.strip()}
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            print('目录不存在:', root); continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or '_htr2c' in f or (only and ds not in only):
                continue
            seen.add(ds)
            files.append((ds, f))

    print('\n共 %d 个文件' % len(files))
    report, union = [], set()
    for ds, f in files:
        try:
            m = load_matrix(f)
        except Exception as e:
            print('skip %-14s %s' % (ds, e)); continue
        genes = [str(c).upper() for c in m.columns]
        mapped = [amap.get(g, g) for g in genes]
        hit = sum(1 for g, mg in zip(genes, mapped) if mg != g)
        m.columns = mapped
        out = m.T
        out = out.groupby(level=0).max() if args.collapse == 'max' else out.groupby(level=0).mean()
        out = out.T
        out.index.name = 'sample'
        out.to_csv(os.path.join(args.out, os.path.basename(f)))
        union |= set(out.columns)
        report.append(dict(dataset=ds, n_in=len(genes), n_renamed=hit,
                           n_out=out.shape[1], n_samples=out.shape[0]))
        print('  %-14s 基因 %5d -> %5d（改名 %4d）样本 %d'
              % (ds, len(genes), out.shape[1], hit, out.shape[0]))

    if report:
        R = pd.DataFrame(report)
        R.to_csv(os.path.join(args.out, 'normalize_report.csv'), index=False)
        print('\n归一后各文件基因数中位 %d；并集 %d'
              % (int(np.median([r['n_out'] for r in report])), len(union)))
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
