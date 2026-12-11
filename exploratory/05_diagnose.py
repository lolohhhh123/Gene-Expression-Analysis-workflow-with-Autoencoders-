# -*- coding: utf-8 -*-
"""Diagnose the smoke-test issues: data loading, model learning, and Jaccard logic."""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daelin_core as core
core.require('2026-12-04b')

ap = argparse.ArgumentParser()
ap.add_argument('--input', default=os.path.expanduser('~/GAN/DAEvsVAE/symbol/AD'))
ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--budget_steps', type=int, default=3000)
ap.add_argument('--datasets', default='')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
args = ap.parse_args()

device = torch.device(args.device)
names = [s.strip() for s in args.datasets.split(',') if s.strip()]
files = sorted(glob.glob(os.path.join(args.input, '*.csv'))) + \
        sorted(glob.glob(os.path.join(args.input, '*.xlsx')))
files = [f for f in files if not names or os.path.splitext(os.path.basename(f))[0] in names]

print('=== 1) 数据加载体检 ===')
print('%-12s %5s %5s %5s %7s %-6s %-6s %s' % ('dataset', 'n', 'case', 'ctrl', 'genes', 'log2', 'fmt', 'state'))
ok = []
rows = []
for f in files:
    ds = os.path.splitext(os.path.basename(f))[0]
    try:
        X, y, genes, info = core.load_matrix(f)
    except Exception as e:
        print('%-12s  load error: %s' % (ds, e)); continue
    ncase, nctrl = info['n_case'], info['n_control']
    log2 = X.max() > 100
    state = 'OK'
    if info['n_samples'] < 6: state = 'too small'
    elif ncase < 3 or nctrl < 3: state = 'imbalanced'
    print('%-12s %5d %5d %5d %7d %-6s %-6s %s'
          % (ds, info['n_samples'], ncase, nctrl, info['n_genes'], log2, info.get('label_source', '?'), state))
    if state == 'OK':
        ok.append(f)
    rows.append(dict(dataset=ds, n=info['n_samples'], n_case=ncase, n_ctrl=nctrl,
                     n_genes=info['n_genes'], log2=log2, label_source=info.get('label_source', ''),
                     state=state))
pd.DataFrame(rows).to_csv('diagnose_datasets.csv', index=False)

print('\n=== 2) 训练检查（预算 %d 步，最大 %d epoch；判断模型能否学到组间差）=== '
      % (args.budget_steps, args.epochs))
print('%-12s %4s %7s %7s %8s %9s %s' % ('dataset', 'dim', 'recon_mse', 'rho', 'rho_abs', 'steps', 'note'))
diag = []
for f in ok[:12]:
    ds = os.path.splitext(os.path.basename(f))[0]
    X, y, genes, info = core.load_matrix(f)
    Xz, keep, _ = core.preprocess(X, max_genes=20000)
    torch.manual_seed(42); np.random.seed(42)
    latent = core.suggest_latent(len(y))
    model = core.DAE(input_dim=Xz.shape[1], latent_dim=latent,
                     hidden_dims=(128, 64), use_film=True, decoder='linear').to(device)
    model, best, tinfo = core.train(model, Xz, y, device, epochs=args.epochs, lr=1e-3,
                                    alpha=1.0, beta=1e-4, patience=15, seed=42,
                                    budget_steps=args.budget_steps)
    cls = core.compute_cls(model, Xz, y, device)
    eff = Xz[y == 1].mean(0) - Xz[y == 0].mean(0)
    from scipy.stats import spearmanr
    rho = float(spearmanr(cls, eff).correlation)
    rho_abs = float(spearmanr(np.abs(cls), np.abs(eff)).correlation)
    note = 'OK' if rho > 0.5 else ('weak' if rho > 0.2 else '**model did not fit**')
    mse = core.recon_mse(model, Xz, y, device)
    print('%-12s %4d %7.3f %7.3f %8.3f %9d %s' % (ds, latent, mse, rho, rho_abs, tinfo['steps'], note))
    diag.append(dict(dataset=ds, latent=latent, recon_mse=mse, steps=tinfo['steps'],
                     val_loss=best, rho=rho, rho_abs=rho_abs, note=note))
if diag:
    pd.DataFrame(diag).to_csv('diagnose_training.csv', index=False)
    df = pd.DataFrame(diag)
    print('\nrho 中位数 %.3f ; rho>0.5 的比例 %.0f%%' % (df['rho'].median(), 100 * (df['rho'] > 0.5).mean()))

print('\n=== 3) Jaccard 口径检查 ===')
print('说明：论文里的 cross-dataset Jaccard 是"同一个方法、不同数据集"两两比较；')
print('      smoke 里 02 的 Jaccard 是"不同变体"之间比较 —— 口径错了，已修。')
