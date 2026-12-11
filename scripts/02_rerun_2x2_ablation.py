#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_rerun_2x2_ablation.py — 单组件 + 2×2 消融（回应 R1-1/R1-2/R2-4/R3-8）

变体
----
  Full            FiLM + 分类损失 + L1 + 线性解码器（论文完整模型）
  noFiLM          −FiLM
  noCLS           −分类损失 (alpha=0)
  noFiLM_noCLS    −FiLM −分类损失
  noL1            −L1 (beta=0)
  nonlinear       −线性解码器（MLP；此时 L1 无意义，beta=0）

指标（口径与论文一致）
--------------------
  Jaccard@K     ：同一变体下，**不同数据集**的 top-K 两两 Jaccard 的均值（跨数据集一致性）
  Spearman_vs_Full：该变体的**跨数据集聚合排序**与 Full 聚合排序的 Spearman

用法
----
    # 冒烟（1 数据集 × 30 epoch × 1 seed，约 1 分钟）
    python3 02_rerun_2x2_ablation.py --input path/to/matrices \
        --out results/02_ablation --smoke

    # 正式（先 1 个 seed，确认后再加）
    python3 02_rerun_2x2_ablation.py --input path/to/matrices \
        --out results/02_ablation --seeds 42 --min_datasets 3 --device cuda
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daelin_core as core
core.require('2026-12-04b')

VARIANTS = {
    'Full':         dict(use_film=True,  alpha=1.0, beta=1e-4, decoder='linear'),
    'noFiLM':       dict(use_film=False, alpha=1.0, beta=1e-4, decoder='linear'),
    'noCLS':        dict(use_film=True,  alpha=0.0, beta=1e-4, decoder='linear'),
    'noFiLM_noCLS': dict(use_film=False, alpha=0.0, beta=1e-4, decoder='linear'),
    'noL1':         dict(use_film=True,  alpha=1.0, beta=0.0,  decoder='linear'),
    'nonlinear':    dict(use_film=True,  alpha=1.0, beta=0.0,  decoder='mlp'),
}
TOPK = [100, 200, 500, 1000]


def list_inputs(input_dirs, names, min_samples, min_class):
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]
    files, seen = [], set()
    for d in input_dirs:
        if not os.path.isdir(d):
            print('  目录不存在:', d); continue
        for f in sorted(glob.glob(os.path.join(d, '*.csv')) +
                        glob.glob(os.path.join(d, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen:
                continue
            seen.add(ds)
            files.append(f)
    out = []
    for f in files:
        ds = os.path.splitext(os.path.basename(f))[0]
        if names and ds not in names:
            continue
        try:
            X, y, genes, info = core.load_matrix(f)
        except Exception as e:
            print('  skip %-12s load error: %s' % (ds, e)); continue
        if info['n_samples'] < min_samples or info['n_case'] < min_class or info['n_control'] < min_class:
            print('  skip %-12s n=%d (%d/%d)' % (ds, info['n_samples'], info['n_case'], info['n_control']))
            continue
        out.append((ds, f))
    return out


def run_one(f, cfg, seed, args, device):
    X, y, genes, info = core.load_matrix(f)
    Xz, keep, log_applied = core.preprocess(X, max_genes=args.max_genes)
    gk = [genes[i] for i in keep]
    torch.manual_seed(seed); np.random.seed(seed)
    latent = min(args.latent_dim, core.suggest_latent(len(y)))
    model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                     hidden_dims=(128, 64), use_film=cfg['use_film'],
                     dropout=0.2, decoder=cfg['decoder']).to(device)
    model, best, tinfo = core.train(model, Xz, y, device, epochs=args.epochs, lr=args.lr,
                                    alpha=cfg['alpha'], beta=cfg['beta'], patience=args.patience,
                                    seed=seed, budget_steps=args.budget_steps)
    imp = core.importance(model, Xz, y, device, seed=seed)
    return dict(zip(gk, imp)), dict(n=len(y), n_genes=len(gk), log2=log_applied, best_val=best,
                                    latent=latent, steps=tinfo['steps'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+',
                    required=True,
                    help='一个或多个目录；同名数据集以先出现的为准')
    ap.add_argument('--out', default='results/02_ablation')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--variants', default='', help='逗号分隔；只跑这些变体（默认全部）')
    ap.add_argument('--bootstrap_datasets', type=int, default=0,
                    help='>0 时对数据集做 bootstrap，给出 Jaccard 的标准差（不需要重训）')
    ap.add_argument('--min_datasets', type=int, default=3, help='聚合排序要求的最少数据集数')
    ap.add_argument('--min_samples', type=int, default=6)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--budget_steps', type=int, default=3000)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.budget_steps, args.seeds, args.min_datasets = 60, 300, [42], 2

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    core.save_json(os.path.join(args.out, 'args.json'), dict(vars(args), variants=VARIANTS, topk=TOPK))

    files = list_inputs(args.input, names, args.min_samples, args.min_class)
    if not files:
        print('没有可用数据集（检查 --input / --min_samples）；可先跑 05_diagnose.py')
        return 1
    if args.smoke:
        files = files[:1]
    print('数据集 %d 个: %s' % (len(files), ', '.join(d for d, _ in files)))
    print('变体 %d 个 × seeds %s ; device=%s' % (len(VARIANTS), args.seeds, device))

    meta_rows = []
    summary = []          # (seed, variant, Jaccard@K..., Spearman_vs_Full)
    agg_rankings = {}     # (seed, variant) -> [genes]

    only = {v.strip() for v in args.variants.split(',') if v.strip()}
    todo = [(v, c) for v, c in VARIANTS.items() if not only or v in only]
    if only:
        miss = only - set(VARIANTS)
        if miss:
            print('未知变体:', ', '.join(sorted(miss)))
    print('本次运行变体:', ', '.join(v for v, _ in todo))

    for seed in args.seeds:
        for vname, cfg in todo:
            per_ds = {}
            for ds, f in files:
                out_csv = os.path.join(args.out, 'per_dataset',
                                       '%s__%s__seed%d.csv' % (vname, ds, seed))
                if os.path.exists(out_csv) and not args.overwrite:
                    df = pd.read_csv(out_csv)
                    per_ds[ds] = dict(zip(df['gene'], df['importance']))
                    continue
                t0 = time.time()
                d, meta = run_one(f, cfg, seed, args, device)
                per_ds[ds] = d
                meta.update(dataset=ds, variant=vname, seed=seed, seconds=round(time.time() - t0, 1))
                meta_rows.append(meta)
                os.makedirs(os.path.dirname(out_csv), exist_ok=True)
                pd.DataFrame({'gene': list(d), 'importance': list(d.values())}) \
                    .sort_values('importance', ascending=False).to_csv(out_csv, index=False)
                print('  %-12s %-13s seed%-3d n=%-4d genes=%-6d %.1fs'
                      % (ds, vname, seed, meta['n'], meta['n_genes'], meta['seconds']))

            # 跨数据集 Jaccard（论文口径）
            ds_rank = {ds: [g for g, _ in sorted(d.items(), key=lambda kv: -kv[1])]
                       for ds, d in per_ds.items()}
            row = dict(seed=seed, variant=vname)
            for k in TOPK:
                row['Jaccard_top%d' % k] = core.mean_pairwise_jaccard(ds_rank, k)
            if args.bootstrap_datasets > 0 and len(ds_rank) >= 3:
                rng = np.random.default_rng(seed)
                names = list(ds_rank)
                boot = {k: [] for k in TOPK}
                for b in range(args.bootstrap_datasets):
                    pick = rng.choice(len(names), len(names), replace=True)
                    sub = {'%s#%d' % (names[i], j): ds_rank[names[i]]
                           for j, i in enumerate(pick)}
                    for k in TOPK:
                        v = core.mean_pairwise_jaccard(sub, k)
                        if np.isfinite(v):
                            boot[k].append(v)
                for k in TOPK:
                    row['Jaccard_top%d_sd' % k] = float(np.std(boot[k])) if boot[k] else np.nan
            # 聚合排序
            agg = core.aggregate(per_ds, min_datasets=args.min_datasets)
            agg_rankings[(seed, vname)] = [g for g, _, _ in agg]
            pd.DataFrame(agg, columns=['gene', 'mean_z', 'n_datasets']) \
                .to_csv(os.path.join(args.out, 'ranking_%s_seed%d.csv' % (vname, seed)), index=False)
            summary.append(row)

    # Spearman vs Full（聚合排序）
    for row in summary:
        full = agg_rankings.get((row['seed'], 'Full'))
        mine = agg_rankings.get((row['seed'], row['variant']))
        if not full or not mine:
            row['Spearman_vs_Full'] = np.nan
            continue
        pos_full = {g: i for i, g in enumerate(full)}
        common = [g for g in mine if g in pos_full]
        if len(common) > 10:
            row['Spearman_vs_Full'] = core.spearman([mine.index(g) for g in common],
                                                    [pos_full[g] for g in common])
        else:
            row['Spearman_vs_Full'] = np.nan

    if summary:
        S = pd.DataFrame(summary)
        out_csv = os.path.join(args.out, 'ablation_summary_by_seed.csv')
        if only and os.path.exists(out_csv):
            old = pd.read_csv(out_csv)
            old = old[~old['variant'].isin(only)]
            S = pd.concat([old, S], ignore_index=True)
            S = S.sort_values(['seed', 'variant']).reset_index(drop=True)
        S.to_csv(out_csv, index=False)
        cols = [c for c in S.columns if c.startswith('Jaccard') or c == 'Spearman_vs_Full']
        print('\n=== 汇总（seed 间均值 ± SD）===')
        print(S.groupby('variant')[cols].agg(['mean', 'std']).round(4).to_string())
        S.groupby('variant')[cols].agg(['mean', 'std']).round(5) \
            .to_csv(os.path.join(args.out, 'ablation_summary_mean_sd.csv'))
    if meta_rows:
        pd.DataFrame(meta_rows).to_csv(os.path.join(args.out, 'run_meta.csv'), index=False)
    print('\n输出目录:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
