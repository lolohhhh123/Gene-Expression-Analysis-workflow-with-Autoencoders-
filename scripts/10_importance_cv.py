#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
10_importance_cv.py — 交叉验证版重要性（与单次划分并排，两套都保留）

为什么两套都留
--------------
共向性关心的是**方向**，不是表达量大小。小样本数据集即便噪声大，也是"哪些基因同向"
的一次投票；不该因为 n 小就丢掉。需要控制的是**估计的不稳定性**——换个划分排名就变。
所以：
  - 单次划分版（00_retrain_main.py）保留，作为主分析，可复现论文原有流程；
  - 交叉验证版（本脚本）并排产出，用多折平均 + 入选频率衡量稳定性；
  - 两者都落盘，最后自动比对（--compare）。

流程
----
  每折：在 K-1 折上训练 → 用该折模型算全部样本的 |W|·RF 重要性
  跨折：重要性取平均、记录 top-K 入选频率（stability selection 的入选概率）
  CLS ：各折 CLS 取平均，存为 cls.npy，供 01/06 直接读取

划分策略
--------
  n < 12            -> 留一法（LOO，每折训练 n-1 个）
  n >= 12           -> 分层 K 折，K = min(5, 最小类样本数)

用法
----
    # 交叉验证版
    python3 10_importance_cv.py --input matrices_mapped \
        --out processed_cv --device cuda

    # 跑完与单次划分版比对
    python3 10_importance_cv.py --input matrices_mapped --out processed_cv \
        --compare processed_clean --device cuda
"""
import argparse
import glob
import json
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


def stratified_folds(y, k, seed):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, v in enumerate(idx):
            folds[i % k].append(v)
    return [np.array(sorted(f), dtype=int) for f in folds]


def make_splits(y, seed):
    n = len(y)
    min_class = int(min((y == 1).sum(), (y == 0).sum()))
    if n < 12:
        # 留一法
        return [np.array([i for i in range(n) if i != t]) for t in range(n)], \
               [np.array([t]) for t in range(n)], 'loo'
    k = int(min(5, min_class))
    k = max(2, k)
    folds = stratified_folds(y, k, seed)
    tr, va = [], []
    for i in range(k):
        va.append(folds[i])
        tr.append(np.concatenate([folds[j] for j in range(k) if j != i]))
    return tr, va, 'kfold%d' % k


def one_fold(Xz, y, tr, va, seed, args, device):
    latent = min(args.latent_dim, core.suggest_latent(len(tr)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                     hidden_dims=(128, 64), use_film=True, decoder='linear').to(device)
    model, best, tinfo = core.train(model, Xz, y, device, epochs=args.epochs, lr=args.lr,
                                    alpha=1.0, beta=1e-4, patience=args.patience,
                                    seed=seed, budget_steps=args.budget_steps,
                                    split=(tr, va))
    with torch.no_grad():
        cond = torch.nn.functional.one_hot(torch.from_numpy(y).long(), 2).float().to(device)
        Z = model.encode(torch.from_numpy(Xz).to(device), cond).cpu().numpy()
    imp = core.importance(model, Xz, y, device, seed=seed)
    W = core.decoder_weight(model).detach().cpu().numpy()
    dz = Z[y == 1].mean(0) - Z[y == 0].mean(0)
    return imp, W @ dz, best, tinfo['steps'], latent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+',
                    required=True)
    ap.add_argument('--out', default='processed_cv')
    ap.add_argument('--compare', default='', help='单次划分版目录（含 importance.csv）')
    ap.add_argument('--datasets', default='')
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--budget_steps', type=int, default=1500)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent_dim', type=int, default=32)
    ap.add_argument('--max_genes', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--min_samples', type=int, default=6)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.budget_steps, args.epochs = 200, 50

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

    meta = []
    for f in files:
        ds = os.path.splitext(os.path.basename(f))[0]
        try:
            X, y, genes, info = core.load_matrix(f)
        except Exception as e:
            print('skip %-12s %s' % (ds, e)); continue
        if info['n_samples'] < args.min_samples or info['n_case'] < args.min_class \
                or info['n_control'] < args.min_class:
            print('skip %-12s n=%d (%d/%d)' % (ds, info['n_samples'], info['n_case'], info['n_control']))
            continue
        Xz, keep, log_applied = core.preprocess(X, max_genes=args.max_genes)
        gk = [genes[i] for i in keep]
        trs, vas, scheme = make_splits(y, args.seed)

        t0 = time.time()
        imps, clss, bests, steps, latents = [], [], [], [], []
        for i, (tr, va) in enumerate(zip(trs, vas)):
            imp, cls, best, st, lat = one_fold(Xz, y, tr, va, args.seed + i, args, device)
            imps.append(imp); clss.append(cls); bests.append(best); steps.append(st); latents.append(lat)
        imp_mat = np.vstack(imps)
        imp_mean = imp_mat.mean(0)
        imp_sd = imp_mat.std(0)
        cls_mean = np.mean(np.vstack(clss), axis=0)

        order = np.argsort(-imp_mean)
        topk = set(order[:args.topk])
        freq = (imp_mat >= np.sort(imp_mat, axis=1)[:, -args.topk][:, None]).mean(0)

        d = os.path.join(args.out, ds)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'X.npy'), Xz)
        np.save(os.path.join(d, 'y.npy'), y.astype(np.float32))
        np.save(os.path.join(d, 'cls.npy'), cls_mean)
        with open(os.path.join(d, 'genes.txt'), 'w') as fh:
            fh.write('\n'.join(gk) + '\n')
        pd.DataFrame({'gene': gk, 'importance_mean': imp_mean, 'importance_sd': imp_sd,
                      'topk_freq': freq}).sort_values('importance_mean', ascending=False) \
            .to_csv(os.path.join(d, 'importance.csv'), index=False)

        meta.append(dict(dataset=ds, n=len(y), n_case=info['n_case'], n_ctrl=info['n_control'],
                         n_genes=len(gk), log2=log_applied, scheme=scheme, n_folds=len(trs),
                         latent=int(np.median(latents)), mean_steps=float(np.mean(steps)),
                         best_val=float(np.mean(bests)), seconds=round(time.time() - t0, 1)))
        print('%-12s n=%-4d %-7s folds=%-2d genes=%-6d val=%.4f %.1fs'
              % (ds, len(y), scheme, len(trs), len(gk), np.mean(bests), time.time() - t0))

    if meta:
        pd.DataFrame(meta).to_csv(os.path.join(args.out, 'cv_meta.csv'), index=False)
        pd.DataFrame(meta).to_csv(os.path.join(args.out, 'retrain_meta.csv'), index=False)

    # ---- 与单次划分版对比
    if args.compare and os.path.isdir(args.compare):
        rows = []
        for m in meta:
            ds = m['dataset']
            pcv = os.path.join(args.out, ds, 'importance.csv')
            p1 = os.path.join(args.compare, ds, 'importance.csv')
            if not (os.path.exists(pcv) and os.path.exists(p1)):
                continue
            a = pd.read_csv(pcv).set_index('gene')['importance_mean']
            b = pd.read_csv(p1).set_index('gene')['importance']
            common = a.index.intersection(b.index)
            if len(common) < 50:
                continue
            rho = core.spearman(a.loc[common].values, b.loc[common].values)
            ta = set(a.sort_values(ascending=False).head(args.topk).index)
            tb = set(b.sort_values(ascending=False).head(args.topk).index)
            rows.append(dict(dataset=ds, n=m['n'], n_common=len(common), spearman_cv_vs_single=rho,
                             jaccard_topk=len(ta & tb) / max(1, len(ta | tb))))
        if rows:
            C = pd.DataFrame(rows).sort_values('spearman_cv_vs_single')
            C.to_csv(os.path.join(args.out, 'cv_vs_single.csv'), index=False)
            print('\n=== 交叉验证 vs 单次划分（逐数据集）===')
            print(C.round(3).to_string(index=False))
            print('\n中位 Spearman = %.3f ; 中位 Jaccard@%d = %.3f'
                  % (C['spearman_cv_vs_single'].median(), args.topk, C['jaccard_topk'].median()))

    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
