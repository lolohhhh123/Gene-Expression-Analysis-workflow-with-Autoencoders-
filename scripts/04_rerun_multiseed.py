#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_rerun_multiseed.py — 种子可重复性（回应 R2-3 / R2-5 / R3-6）

回答两个问题：
  (a) 同一数据集、不同随机种子，基因重要性排序有多稳定？（per-dataset）
  (b) 跨数据集聚合之后的最终排序有多稳定？（aggregate）

用法
----
    python3 04_rerun_multiseed.py --input path/to/matrices \
        --out results/04_multiseed \
        --seeds 1 2 3 4 5 --device cuda

    # 冒烟
    python3 04_rerun_multiseed.py --input path/to/matrices \
        --out results/04_multiseed --smoke
"""
import argparse
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daelin_core as core
core.require('2026-12-04b')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+',
                    required=True)
    ap.add_argument('--out', default='results/04_multiseed')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--budget_steps', type=int, default=3000)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.epochs, args.budget_steps = [1, 2], 60, 300

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    core.save_json(os.path.join(args.out, 'args.json'), vars(args))

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            print('目录不存在:', root); continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen:
                continue
            seen.add(ds)
            files.append(f)
    files = [f for f in files if not names or os.path.splitext(os.path.basename(f))[0] in names]
    if args.smoke:
        files = files[:2]

    per_seed_rankings = {}
    per_dataset = []      # (dataset, seed, gene->imp)
    for seed in args.seeds:
        per_ds = {}
        for f in files:
            ds = os.path.splitext(os.path.basename(f))[0]
            csv_out = os.path.join(args.out, 'per_dataset', '%s__seed%d.csv' % (ds, seed))
            if os.path.exists(csv_out):
                df = pd.read_csv(csv_out)
                per_ds[ds] = dict(zip(df['gene'], df['importance']))
                continue
            X, y, genes, info = core.load_matrix(f)
            if info['n_case'] < 3 or info['n_control'] < 3:
                continue
            Xz, keep, _ = core.preprocess(X, max_genes=args.max_genes)
            gk = [genes[i] for i in keep]
            torch.manual_seed(seed); np.random.seed(seed)
            latent = min(args.latent_dim, core.suggest_latent(len(y)))
            model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                             hidden_dims=(128, 64), use_film=True, decoder='linear').to(device)
            model, _, _ = core.train(model, Xz, y, device, epochs=args.epochs, lr=args.lr,
                                     alpha=1.0, beta=1e-4, patience=args.patience, seed=seed,
                                     budget_steps=args.budget_steps)
            imp = core.importance(model, Xz, y, device, seed=seed)
            d = dict(zip(gk, imp))
            per_ds[ds] = d
            os.makedirs(os.path.dirname(csv_out), exist_ok=True)
            pd.DataFrame({'gene': list(d), 'importance': list(d.values())}) \
                .sort_values('importance', ascending=False).to_csv(csv_out, index=False)
            print('  %-12s seed%-3d genes=%d' % (ds, seed, len(d)))
        per_seed_rankings[seed] = core.aggregate(per_ds)
        pd.DataFrame(per_seed_rankings[seed], columns=['gene', 'mean_z', 'n_datasets']) \
            .to_csv(os.path.join(args.out, 'ranking_seed%d.csv' % seed), index=False)

    # (a) per-dataset seed stability
    rows = []
    for f in files:
        ds = os.path.splitext(os.path.basename(f))[0]
        imps = []
        for seed in args.seeds:
            p = os.path.join(args.out, 'per_dataset', '%s__seed%d.csv' % (ds, seed))
            if os.path.exists(p):
                imps.append(pd.read_csv(p).set_index('gene')['importance'])
        if len(imps) < 2:
            continue
        for a, b in itertools.combinations(range(len(imps)), 2):
            ga, gb = imps[a], imps[b]
            common = ga.index.intersection(gb.index)
            rho = core.spearman(ga.loc[common].values, gb.loc[common].values) if len(common) > 10 else np.nan
            top200_a = set(ga.sort_values(ascending=False).head(200).index)
            top200_b = set(gb.sort_values(ascending=False).head(200).index)
            rows.append(dict(dataset=ds, seed_a=args.seeds[a], seed_b=args.seeds[b],
                             n_common=len(common), spearman=rho,
                             jaccard_top200=len(top200_a & top200_b) / len(top200_a | top200_b)))
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, 'per_dataset_seed_stability.csv'), index=False)
        print('\n=== 每个数据集的种子稳定性 ===')
        print(df.groupby('dataset')[['spearman', 'jaccard_top200']].mean().round(4).to_string())
        print('\n总体: spearman=%.3f, jaccard_top200=%.3f'
              % (df['spearman'].mean(), df['jaccard_top200'].mean()))

    # (b) aggregate-level seed stability
    import itertools as it
    agg_rows = []
    for s1, s2 in it.combinations(args.seeds, 2):
        if s1 not in per_seed_rankings or s2 not in per_seed_rankings:
            continue
        g1 = [r[0] for r in per_seed_rankings[s1]]
        g2 = [r[0] for r in per_seed_rankings[s2]]
        common = [g for g in g1 if g in set(g2)]
        rho = core.spearman([g1.index(g) for g in common], [g2.index(g) for g in common]) if len(common) > 10 else np.nan
        agg_rows.append(dict(seed_a=s1, seed_b=s2, n_common=len(common), spearman=rho,
                             jaccard_top200=core.jaccard_topk(g1, g2, 200),
                             jaccard_top500=core.jaccard_topk(g1, g2, 500)))
    if agg_rows:
        pd.DataFrame(agg_rows).to_csv(os.path.join(args.out, 'aggregate_seed_stability.csv'), index=False)
        d = pd.DataFrame(agg_rows)
        print('\n=== 聚合排序的种子稳定性 ===')
        print(d[['spearman', 'jaccard_top200', 'jaccard_top500']].agg(['mean', 'std']).round(4).to_string())
    print('\n输出目录:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
