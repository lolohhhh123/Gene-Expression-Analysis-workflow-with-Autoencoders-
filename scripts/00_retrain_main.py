#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00_retrain_main.py — 用统一预处理重训主模型，并保存 CLS 所需产物

为什么先跑这个
--------------
现有 `processed/` 里的模型是在"有的线性、有的 log2、无种子"的条件下训练的。
在判断"共向性是否成立"之前，必须先用**统一预处理**重训一遍，否则分不清
"信号弱"是生物学原因还是预处理造成。

输出目录结构与 processed/ 一致（W/Z/y/X/genes.txt），因此 01_cls_concordance.py
可以直接指向新目录复算。

用法
----
    python3 00_retrain_main.py --input path/to/matrices \
        --out path/to/processed --seed 42 --device cuda

    # 冒烟
    python3 00_retrain_main.py --input path/to/matrices \
        --out processed_smoke --smoke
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+',
                    required=True,
                    help='一个或多个目录；同名数据集以先出现的为准（修好的放前面）')
    ap.add_argument('--out', default='processed_clean')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--epochs', type=int, default=2000, help='最大 epoch 数（实际由 budget_steps 决定）')
    ap.add_argument('--budget_steps', type=int, default=3000, help='每个数据集至少走的梯度步数')
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--min_samples', type=int, default=6,
                    help='少于这个样本数直接跳过（默认 6）')
    ap.add_argument('--min_class', type=int, default=3,
                    help='任一类少于这个数就跳过（默认 3）')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.budget_steps = 60, 300

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    core.save_json(os.path.join(args.out, 'args.json'), vars(args))

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            print('目录不存在，跳过:', root); continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or (names and ds not in names):
                continue
            seen.add(ds)
            files.append(f)
    if args.smoke:
        files = files[:1]

    meta, skipped = [], []
    for f in files:
        ds = os.path.splitext(os.path.basename(f))[0]
        try:
            X, y, genes, info = core.load_matrix(f)
        except Exception as e:
            print('skip %-12s %s' % (ds, e)); continue
        if info['n_samples'] < args.min_samples or info['n_case'] < args.min_class \
                or info['n_control'] < args.min_class:
            reason = []
            if info['n_samples'] < args.min_samples:
                reason.append('n<%d' % args.min_samples)
            if info['n_case'] < args.min_class:
                reason.append('case<%d' % args.min_class)
            if info['n_control'] < args.min_class:
                reason.append('control<%d' % args.min_class)
            print('skip %-12s n=%d case=%d ctrl=%d  (%s)'
                  % (ds, info['n_samples'], info['n_case'], info['n_control'], ', '.join(reason)))
            skipped.append(dict(dataset=ds, n=info['n_samples'], n_case=info['n_case'],
                                n_ctrl=info['n_control'], n_genes=info['n_genes'],
                                reason=';'.join(reason)))
            continue
        Xz, keep, log_applied = core.preprocess(X, max_genes=args.max_genes)
        genes_kept = [genes[i] for i in keep]

        t0 = time.time()
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        latent = min(args.latent_dim, core.suggest_latent(len(y)))
        model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                         hidden_dims=(128, 64), use_film=True, decoder='linear').to(device)
        model, best, tinfo = core.train(model, Xz, y, device, epochs=args.epochs, lr=args.lr,
                                        alpha=1.0, beta=1e-4, patience=args.patience,
                                        seed=args.seed, budget_steps=args.budget_steps)
        W = core.decoder_weight(model).detach().cpu().numpy()
        with torch.no_grad():
            cond = torch.nn.functional.one_hot(torch.from_numpy(y).long(), 2).float().to(device)
            Z = model.encode(torch.from_numpy(Xz).to(device), cond).cpu().numpy()

        d = os.path.join(args.out, ds)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'X.npy'), Xz)
        np.save(os.path.join(d, 'y.npy'), y.astype(np.float32))
        np.save(os.path.join(d, 'W.npy'), W)
        np.save(os.path.join(d, 'Z.npy'), Z)
        with open(os.path.join(d, 'genes.txt'), 'w') as fh:
            fh.write('\n'.join(genes_kept) + '\n')
        imp = core.importance(model, Xz, y, device, seed=args.seed)
        pd.DataFrame({'gene': genes_kept, 'importance': imp}) \
            .sort_values('importance', ascending=False) \
            .to_csv(os.path.join(d, 'importance.csv'), index=False)
        torch.save(model.state_dict(), os.path.join(d, 'model.pth'))

        meta.append(dict(dataset=ds, n=len(y), n_case=info['n_case'], n_ctrl=info['n_control'],
                         n_genes=Xz.shape[1], log2=log_applied, best_val=best,
                         latent=latent, steps=tinfo['steps'], batch=tinfo['batch_size'],
                         seconds=round(time.time() - t0, 1)))
        print('%-12s n=%-4d genes=%-6d log2=%-5s val=%.5f %.1fs'
              % (ds, len(y), Xz.shape[1], log_applied, best, time.time() - t0))

    if meta:
        pd.DataFrame(meta).to_csv(os.path.join(args.out, 'retrain_meta.csv'), index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(os.path.join(args.out, 'skipped.csv'), index=False)
        print('\n跳过 %d 个数据集（原因见 %s/skipped.csv）' % (len(skipped), args.out))
    print('\n输出:', args.out)
    print('下一步: python3 01_cls_concordance.py --processed %s --out <结果目录>' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
