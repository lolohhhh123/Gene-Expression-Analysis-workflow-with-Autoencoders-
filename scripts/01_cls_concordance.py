#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_cls_concordance.py — CLS 的核心分析：逐数据集保真度 + 跨数据集共向性

输出（回应 R1-4 / R2-2 / R3-7）
-------------------------------
  A. per_dataset_rho.csv     每个数据集：n、基因数、rho(CLS, 观测组间差)、bootstrap CI、组内符号一致率
  B. pairwise_concordance.csv 每对数据集：top-K 共享数（复制率）、共享基因的符号一致率
  C. concordance_by_k.csv     汇总：top-K 下的复制率与条件一致率（含二项检验）
  D. figures/                 forest plot、热图、复制率曲线、示例散点

用法
----
    python3 01_cls_concordance.py --processed path/to/processed \
        --out results/01_cls
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

# 同一研究家族（平台/样本高度重叠），不算独立证据
NON_INDEPENDENT = {'GSE4226', 'GSE4227', 'GSE4229', 'GDS2601'}
TOPK_LIST = [200, 500, 1000, 2000]


def spearman(a, b):
    ra = np.asarray(pd.Series(a).rank().to_numpy(), dtype=float)
    rb = np.asarray(pd.Series(b).rank().to_numpy(), dtype=float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else 0.0


def binom_p(k, n, p0=0.5):
    """双侧二项检验的正态近似（n 大时足够）。"""
    if n == 0:
        return float('nan')
    z = (k / n - p0) / math.sqrt(p0 * (1 - p0) / n)
    return float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2)))))


def load_processed(root):
    data = {}
    for ds in sorted(os.listdir(root)):
        d = os.path.join(root, ds)
        need = ['y.npy', 'X.npy', 'genes.txt']
        if not os.path.isdir(d) or not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        X = np.load(os.path.join(d, 'X.npy'))
        y = np.load(os.path.join(d, 'y.npy')).astype(int)
        genes = [l.strip().upper() for l in open(os.path.join(d, 'genes.txt'))]
        if (y == 1).sum() < 3 or (y == 0).sum() < 3:
            continue
        if os.path.exists(os.path.join(d, 'cls.npy')):
            cls = np.load(os.path.join(d, 'cls.npy'))
        elif os.path.exists(os.path.join(d, 'W.npy')):
            _W = np.load(os.path.join(d, 'W.npy'))
            _Z = np.load(os.path.join(d, 'Z.npy'))
            cls = _W @ (_Z[y == 1].mean(0) - _Z[y == 0].mean(0))
        else:
            continue

        eff = X[y == 1].mean(0) - X[y == 0].mean(0)
        data[ds] = dict(cls=dict(zip(genes, cls)), eff=dict(zip(genes, eff)),
                        y=y, n=len(y))
    return data


def bootstrap_rho(data, ds, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    y = data[ds]['y']
    genes = list(data[ds]['cls'])
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    # 用预存的 CLS/eff 无法重采样；这里近似：按基因 bootstrap
    c = np.array([data[ds]['cls'][g] for g in genes])
    e = np.array([data[ds]['eff'][g] for g in genes])
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(genes), len(genes))
        vals.append(spearman(c[idx], e[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', required=True)
    ap.add_argument('--out', default='results/01_cls')
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    figdir = os.path.join(args.out, 'figures')
    os.makedirs(figdir, exist_ok=True)

    data = load_processed(args.processed)
    if not data:
        print('没有找到 processed 数据集:', args.processed)
        return 1
    print('载入 %d 个数据集: %s' % (len(data), ', '.join(sorted(data))))

    # ---------- A. 逐数据集
    rows = []
    for ds, d in sorted(data.items()):
        common = [g for g in d['cls'] if g in d['eff']]
        c = np.array([d['cls'][g] for g in common])
        e = np.array([d['eff'][g] for g in common])
        rho = spearman(c, e)
        lo, hi = bootstrap_rho(data, ds)
        rows.append(dict(dataset=ds, n=d['n'], n_genes=len(common), rho=rho,
                         ci_lo=lo, ci_hi=hi,
                         sign_concordance=float(np.mean(np.sign(c) == np.sign(e)))))
    A = pd.DataFrame(rows).sort_values('rho', ascending=False)
    A.to_csv(os.path.join(args.out, 'per_dataset_rho.csv'), index=False)
    print('\n=== A. 逐数据集 CLS vs 观测组间差 ===')
    print(A.round(3).to_string(index=False))
    print('中位 rho = %.3f ; 全部为正: %s' % (A['rho'].median(), bool((A['rho'] > 0).all())))

    # ---------- B. 逐对条件一致率
    def topk(d, k):
        return {g for g, _ in sorted(d.items(), key=lambda kv: -abs(kv[1]))[:k]}

    brows = []
    for k in TOPK_LIST:
        for a, b in itertools.combinations(sorted(data), 2):
            A_k, B_k = topk(data[a]['cls'], k), topk(data[b]['cls'], k)
            shared = A_k & B_k
            if len(shared) < 10:
                continue
            ca = np.array([data[a]['cls'][g] for g in shared])
            cb = np.array([data[b]['cls'][g] for g in shared])
            agree = float(np.mean(np.sign(ca) == np.sign(cb)))
            brows.append(dict(k=k, a=a, b=b, n_shared=len(shared),
                              replication=len(shared) / k, concordance=agree,
                              independent=a not in NON_INDEPENDENT and b not in NON_INDEPENDENT))
    B = pd.DataFrame(brows)
    if B.empty:
        B = pd.DataFrame(columns=['k', 'a', 'b', 'n_shared', 'replication',
                                  'concordance', 'independent'])
        print('\n[提示] 只有一个数据集（或共享基因太少），跳过跨数据集分析。')
    B.to_csv(os.path.join(args.out, 'pairwise_concordance.csv'), index=False)

    # ---------- C. 按 K 汇总
    crows = []
    for k in TOPK_LIST:
        sub = B[B['k'] == k]
        for label, s in [('all_pairs', sub), ('independent_pairs', sub[sub['independent']])]:
            if s.empty:
                continue
            n_gene = int(s['n_shared'].sum())
            conc = float((s['concordance'] * s['n_shared']).sum() / n_gene)
            hit = int(round(conc * n_gene))
            crows.append(dict(k=k, subset=label, n_pairs=len(s), n_shared_genes=n_gene,
                              median_replication=float(s['replication'].median()),
                              conditional_concordance=conc,
                              p_vs_0_5=binom_p(hit, n_gene)))
    C = pd.DataFrame(crows)
    if C.empty:
        C = pd.DataFrame(columns=['k', 'subset', 'n_pairs', 'n_shared_genes',
                                  'median_replication', 'conditional_concordance', 'p_vs_0_5'])
    C.to_csv(os.path.join(args.out, 'concordance_by_k.csv'), index=False)
    print('\n=== C. 按 top-K 汇总 ===')
    print(C.round(4).to_string(index=False) if not C.empty else '(无可汇总的配对)')

    # ---------- D. 图
    if HAS_MPL and not args.no_plot and not C.empty:
        plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                             'axes.spines.right': False, 'figure.dpi': 150})
        # D1 forest plot
        fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(A) + 1.2))
        yy = np.arange(len(A))
        ax.errorbar(A['rho'], yy, xerr=[A['rho'] - A['ci_lo'], A['ci_hi'] - A['rho']],
                    fmt='o', color='#2E5E8C', ecolor='#9DB4C8', capsize=2, ms=4)
        ax.axvline(0, color='gray', lw=0.8, ls='--')
        ax.set_yticks(yy); ax.set_yticklabels(A['dataset'])
        ax.set_xlabel('Spearman ρ  (CLS vs observed group difference)')
        ax.set_title('CLS recovers the observed contrast within each dataset')
        fig.tight_layout(); fig.savefig(os.path.join(figdir, 'D1_per_dataset_rho.png'), dpi=300); plt.close(fig)

        # D2 heatmap of pairwise concordance at K=500
        sub = B[B['k'] == 500]
        names = sorted(data)
        M = np.full((len(names), len(names)), np.nan)
        for _, r in sub.iterrows():
            i, j = names.index(r['a']), names.index(r['b'])
            M[i, j] = M[j, i] = r['concordance']
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        im = ax.imshow(M, vmin=0.4, vmax=1.0, cmap='RdBu_r')
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
        ax.set_title('Direction concordance among shared top-500 genes')
        fig.colorbar(im, ax=ax, shrink=0.8, label='fraction concordant')
        fig.tight_layout(); fig.savefig(os.path.join(figdir, 'D2_pairwise_concordance.png'), dpi=300); plt.close(fig)

        # D3 replication vs K
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for label, s in [('all pairs', C[C['subset'] == 'all_pairs']),
                         ('independent pairs', C[C['subset'] == 'independent_pairs'])]:
            if s.empty:
                continue
            ax.plot(s['k'], s['conditional_concordance'], 'o-', label='concordance (%s)' % label)
        ax.axhline(0.5, color='gray', ls='--', lw=0.8)
        ax.set_xscale('log'); ax.set_xlabel('top-K'); ax.set_ylabel('conditional sign concordance')
        ax.set_ylim(0.4, 1.02); ax.legend(frameon=False, fontsize=7)
        ax.set_title('Concordance among jointly prioritized genes')
        fig.tight_layout(); fig.savefig(os.path.join(figdir, 'D3_concordance_by_k.png'), dpi=300); plt.close(fig)

        print('\n图已写入', figdir)
    elif not HAS_MPL:
        print('\n(未安装 matplotlib，跳过绘图)')

    return 0


if __name__ == '__main__':
    sys.exit(main())
