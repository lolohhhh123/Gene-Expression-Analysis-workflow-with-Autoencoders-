#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
18_merge_permutation.py — 合并分片跑完的置换结果，并做"整体 vs 分层"一致性检查

为什么需要
----------
03 在 3 张卡上分片跑完会得到 3 个目录；本脚本把它们合并成一张表，并按样本量分层，
检查"整体结论"与"局部（大/中/小数据集）结论"是否一致——这是回应"是否挑数据集"的关键。

用法
----
    python3 18_merge_permutation.py \
        --dirs results/03_shard1 results/03_shard2 results/03_shard3 \
        --out results/03_permutation_all
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--alpha', type=float, default=0.05)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sums, nulls = [], []
    for d in args.dirs:
        p = os.path.join(d, 'permutation_summary.csv')
        if os.path.exists(p):
            df = pd.read_csv(p)
            df['shard'] = os.path.basename(d)
            sums.append(df)
        q = os.path.join(d, 'null_samples.csv')
        if os.path.exists(q):
            nulls.append(pd.read_csv(q))
    if not sums:
        raise SystemExit('没有找到 permutation_summary.csv')

    S = pd.concat(sums, ignore_index=True).drop_duplicates(subset=['dataset'])
    S = S.sort_values('n', ascending=False).reset_index(drop=True)
    S['excess_over_q95'] = S['rho_obs'] - S['null_q95']
    S['pass'] = S['p'] <= args.alpha
    S.to_csv(os.path.join(args.out, 'permutation_all.csv'), index=False)

    if nulls:
        pd.concat(nulls, ignore_index=True).to_csv(
            os.path.join(args.out, 'null_samples_all.csv'), index=False)

    print('合并 %d 个数据集（来自 %d 个分片）' % (len(S), len(args.dirs)))
    print('%-12s %5s %8s %8s %8s %8s %6s' % ('dataset', 'n', 'rho_obs', 'null_mean', 'null_q95', 'excess', 'p'))
    for _, r in S.iterrows():
        print('%-12s %5d %8.3f %8.3f %8.3f %8.3f %6.3f'
              % (r['dataset'], r['n'], r['rho_obs'], r['null_mean'], r['null_q95'],
                 r['excess_over_q95'], r['p']))

    n_pass = int(S['pass'].sum())
    print('\n总体: %d/%d 个数据集 p<=%.2f ; rho_obs 中位 %.3f ; 零分布 95%% 分位中位 %.3f'
          % (n_pass, len(S), args.alpha, S['rho_obs'].median(), S['null_q95'].median()))

    # ---- 按样本量三分层
    if len(S) >= 6:
        S['stratum'] = pd.qcut(S['n'], 3, labels=['small', 'medium', 'large'])
        g = S.groupby('stratum', observed=True).agg(
            n_datasets=('dataset', 'count'), n_median=('n', 'median'),
            rho_obs_median=('rho_obs', 'median'), null_q95_median=('null_q95', 'median'),
            excess_median=('excess_over_q95', 'median'), n_pass=('pass', 'sum'))
        g['pass_frac'] = g['n_pass'] / g['n_datasets']
        g.to_csv(os.path.join(args.out, 'permutation_by_size.csv'))
        print('\n按样本量分层:')
        print(g.round(3).to_string())
        consistent = bool((g['excess_median'] > 0).all())
        print('\n分层一致性: %s' % ('一致（每层 rho_obs 都高于零分布 95%% 分位）' if consistent
                                    else '**不一致**，需在正文中说明哪一层驱动了总体结论'))

    summary = dict(n_datasets=int(len(S)), n_pass=n_pass, alpha=args.alpha,
                   datasets=S['dataset'].tolist(),
                   rho_obs_median=float(S['rho_obs'].median()),
                   null_q95_median=float(S['null_q95'].median()),
                   by_size=(json.loads(g.reset_index().to_json(orient='records')) if len(S) >= 6 else None))
    with open(os.path.join(args.out, 'permutation_all_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
