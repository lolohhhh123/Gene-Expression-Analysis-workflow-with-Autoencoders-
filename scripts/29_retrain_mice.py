#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
29_retrain_mice.py — 用与人类 AD 组完全相同的配置训练小鼠衰老（young vs old）模型

为什么需要单独一支
------------------
AD 组（20 个人类数据集）与 aging 组（18 个小鼠数据集）必须用**同一套架构、同一组超参、
同一个随机种子、同一个训练预算**，两组得到的 Z 值才可以直接相减（Z_AD − Z_aging）。
本脚本复用 `daelin_core`，只做三件事与 00 不同：
  1) 显式校验标签（young=0 / old=1），不依赖关键词的模糊匹配
  2) 输出目录独立（默认 processed_mice）
  3) meta 里记录 contrast 类型，便于后续合并分析

用法
----
    python3 29_retrain_mice.py --input mice_aging_norm --out processed_mice --device cuda

    # 冒烟（1 个数据集，300 步）
    python3 29_retrain_mice.py --input mice_aging_norm --out processed_mice_smoke --smoke
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daelin_core as core
core.require('2026-12-04b')

YOUNG_RE = re.compile(r'^young', re.I)
OLD_RE = re.compile(r'^old', re.I)


def expected_labels(path):
    """从列名直接数 young / old，作为标签校验的基准。"""
    try:
        head = pd.read_csv(path, nrows=0)
    except Exception:
        return None, None
    cols = [str(c).strip() for c in head.columns[1:]]
    y = sum(1 for c in cols if YOUNG_RE.match(c))
    o = sum(1 for c in cols if OLD_RE.match(c))
    return y, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', default=['mice_aging_norm'])
    ap.add_argument('--out', default='processed_mice')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--budget_steps', type=int, default=3000)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--min_samples', type=int, default=6)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.budget_steps = 60, 300

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    core.save_json(os.path.join(args.out, 'args.json'), dict(vars(args), contrast='young_vs_old'))
    print('设备: %s | 对比: young(0) vs old(1)' % device)

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            print('目录不存在，跳过:', root); continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            ds = re.sub(r'_normalized$', '', ds)
            if ds in seen or (names and ds not in names):
                continue
            seen.add(ds)
            files.append((ds, f))
    if args.smoke:
        files = files[:1]
    print('待训练数据集: %d 个\n' % len(files))

    meta, skipped = [], []
    for ds, f in files:
        exp_young, exp_old = expected_labels(f)
        try:
            X, y, genes, info = core.load_matrix(f)
        except Exception as e:
            print('skip %-12s %s' % (ds, e)); continue

        # 标签校验：列名里的 young/old 必须与 load_matrix 的结果一致
        mismatch = ''
        if exp_young is not None and (info['n_control'] != exp_young or info['n_case'] != exp_old):
            mismatch = ('列名 young=%s/old=%s 但解析为 control=%d/case=%d'
                        % (exp_young, exp_old, info['n_control'], info['n_case']))
            print('skip %-12s 标签不一致: %s' % (ds, mismatch))
            skipped.append(dict(dataset=ds, reason='label_mismatch: ' + mismatch))
            continue

        if info['n_samples'] < args.min_samples or info['n_case'] < args.min_class \
                or info['n_control'] < args.min_class:
            reason = 'n<%d' % args.min_samples if info['n_samples'] < args.min_samples else \
                     'group<%d' % args.min_class
            print('skip %-12s n=%d young=%d old=%d (%s)'
                  % (ds, info['n_samples'], info['n_control'], info['n_case'], reason))
            skipped.append(dict(dataset=ds, reason=reason,
                                n=info['n_samples'], n_young=info['n_control'],
                                n_old=info['n_case']))
            continue

        Xz, keep, log_applied = core.preprocess(X, max_genes=args.max_genes)
        genes_kept = [genes[i] for i in keep]

        t0 = time.time()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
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

        meta.append(dict(dataset=ds, contrast='young_vs_old', n=len(y),
                         n_young=int(info['n_control']), n_old=int(info['n_case']),
                         n_genes=Xz.shape[1], log2=log_applied, best_val=best, latent=latent,
                         steps=tinfo['steps'], batch=tinfo['batch_size'],
                         seconds=round(time.time() - t0, 1)))
        print('%-12s n=%-4d (young %d / old %d) genes=%-6d log2=%-5s val=%.5f %.1fs'
              % (ds, len(y), info['n_control'], info['n_case'], Xz.shape[1],
                 log_applied, best, time.time() - t0))

    if meta:
        pd.DataFrame(meta).to_csv(os.path.join(args.out, 'retrain_meta.csv'), index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(os.path.join(args.out, 'skipped.csv'), index=False)
        print('\n跳过 %d 个（见 %s/skipped.csv）' % (len(skipped), args.out))
    print('\n完成: %d 个数据集 -> %s' % (len(meta), args.out))
    print('下一步: 与人类 AD 的 importance 合并，计算 Z_AD − Z_aging')
    return 0


if __name__ == '__main__':
    sys.exit(main())
