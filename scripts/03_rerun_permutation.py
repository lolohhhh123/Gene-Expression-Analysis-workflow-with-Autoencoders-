#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_rerun_permutation.py — 全流程标签置换（回应 R2-1 / R2-A2 / R3-7）

旧代码的问题：置换时固定模型、只打乱标签，得到的是"给固定潜表示换个名字"的零分布，
无法回答"标签注入是否制造了 CLS 与观测组间差的一致性"。这里每次置换都**重新训练**。

检验逻辑
--------
  观测值  rho_obs   = corr( CLS(用真实标签训练),  Δ_true )
  零分布  rho_perm  = corr( CLS(用打乱标签训练),  Δ_true )
  p = (1 + #{rho_perm >= rho_obs}) / (1 + n_perm)

  另外记录 corr( CLS_perm, Δ_perm )，用来说明模型在随机标签下仍能拟合"那个随机对比"
  （这是重建能力的正常表现，不是泄漏）。

用法
----
    # 冒烟（1 数据集 / 2 次置换 / 2 epoch）
    python3 03_rerun_permutation.py --input path/to/matrices \
        --out results/03_permutation --smoke

    # 正式：4 个数据集 × 20 次置换
    python3 03_rerun_permutation.py --input path/to/matrices \
        --out results/03_permutation \
        --datasets GSE15222,GSE122063,GSE193391,GSE39420 --n_perm 20 --device cuda
"""
import argparse
import csv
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


def effect(Xz, y):
    return Xz[y == 1].mean(0) - Xz[y == 0].mean(0)


def train_and_cls(Xz, y, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    latent = min(args.latent_dim, core.suggest_latent(len(y)))
    model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                     hidden_dims=(128, 64), use_film=True, decoder='linear').to(device)
    model, _, _ = core.train(model, Xz, y, device, epochs=args.epochs, lr=args.lr,
                             alpha=1.0, beta=1e-4, patience=args.patience, seed=seed,
                             budget_steps=args.budget_steps)
    return model


def spearman(a, b):
    from scipy.stats import spearmanr
    r, _ = spearmanr(a, b)
    return float(r) if np.isfinite(r) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+',
                    required=True)
    ap.add_argument('--out', default='results/03_permutation')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--n_perm', type=int, default=20)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--budget_steps', type=int, default=3000)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.n_perm, args.epochs, args.budget_steps = 2, 60, 300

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
        files = files[:1]
    if not files:
        print('没有匹配的数据集'); return 1

    rows, null_rows = [], []
    for f in files:
        ds = os.path.splitext(os.path.basename(f))[0]
        X, y, genes, info = core.load_matrix(f)
        if info['n_case'] < 3 or info['n_control'] < 3:
            print('skip', ds, info['n_case'], info['n_control']); continue
        Xz, keep, _ = core.preprocess(X, max_genes=args.max_genes)
        delta_true = effect(Xz, y)

        t0 = time.time()
        m = train_and_cls(Xz, y, args.seed, args, device)
        cls_obs = core.compute_cls(m, Xz, y, device)
        rho_obs = spearman(cls_obs, delta_true)
        print('%-10s n=%-4d rho_obs=%.3f (%.1fs)' % (ds, len(y), rho_obs, time.time() - t0))

        rng = np.random.RandomState(1234)
        for i in range(args.n_perm):
            yp = rng.permutation(y)
            mp = train_and_cls(Xz, yp, args.seed + 1 + i, args, device)
            cls_p = core.compute_cls(mp, Xz, yp, device)
            rho_p = spearman(cls_p, delta_true)            # 关键：与"真实"组间差比
            rho_pp = spearman(cls_p, effect(Xz, yp))       # 参考：与"置换后的"组间差比
            null_rows.append(dict(dataset=ds, perm=i, rho_vs_true=rho_p, rho_vs_perm=rho_pp))
            print('    perm %3d  rho(CLS_perm, Δ_true)=%+.3f   rho(CLS_perm, Δ_perm)=%+.3f'
                  % (i, rho_p, rho_pp))

        arr = np.array([r['rho_vs_true'] for r in null_rows if r['dataset'] == ds])
        p = (1 + int((arr >= rho_obs).sum())) / (1 + len(arr))
        rows.append(dict(dataset=ds, n=len(y), n_genes=Xz.shape[1], rho_obs=rho_obs,
                         null_mean=float(arr.mean()), null_sd=float(arr.std()),
                         null_q95=float(np.percentile(arr, 95)), p=p, n_perm=len(arr)))
        pd.DataFrame(null_rows).to_csv(os.path.join(args.out, 'null_samples.csv'), index=False)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, 'permutation_summary.csv'), index=False)
        print('\n=== 汇总 ===')
        print(df.round(4).to_string(index=False))
    print('\n输出目录:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
