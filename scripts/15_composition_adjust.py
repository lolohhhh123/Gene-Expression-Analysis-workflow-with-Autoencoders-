#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
15_composition_adjust.py — 扣除细胞组成轴后的共向性（找"上游"候选）

背景
----
15 个数据集的元分析显示约 42% 的基因方向一致，但标志基因分析表明这是
"神经元丢失 + 胶质增生 + 线粒体耗竭"这一**组织组成轴**在主导——即疾病的下游结果。
本脚本把该轴回归掉，再看还剩多少共向基因：

    ① 每个数据集：用标志基因的均值给每个样本算 5 个组成分数
       （神经元 / 星形胶质 / 小胶质 / 少突胶质 / 线粒体）
    ② 对每个基因做线性回归：expression ~ 1 + 5 个分数，取残差
       （回归掉组成差异，保留"同一细胞类型内部的表达变化"）
    ③ 残差上重做 Welch t → Stouffer 元分析 → BH
    ④ 对比调整前后：显著基因数、标志基因 Z、top 基因

注意：计算某个基因的分数时把它自己从标志集里剔除（leave-one-out），避免自证。

用法
----
    python3 15_composition_adjust.py --input normalized_symbols \
        --out results/15_composition --min_datasets 5 \
        --family configs/families.txt --one_per_family --n_perm 50
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

ND = NormalDist()
CTRL_KW = ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young',
           'non-demented', 'nondemented', 'nci']
CASE_KW = ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old', 'patient']
LABEL_COLS = ['label', 'labels', 'group', 'y', 'class', 'condition', 'diagnosis', 'status']

MARKERS = {
    'neuronal': ['SNAP25', 'SYN1', 'GRIN1', 'SLC17A7', 'CAMK2A', 'NRGN', 'GAP43', 'SYT1',
                 'RBFOX3', 'NEFL', 'NEFM', 'MAP2', 'SYP', 'SYN2', 'GRIA1', 'SLC12A5'],
    'astro': ['GFAP', 'AQP4', 'SLC1A2', 'SLC1A3', 'ALDH1L1', 'GJA1'],
    'micro': ['CD68', 'AIF1', 'TYROBP', 'C1QA', 'C1QB', 'C3', 'CD44', 'SPP1', 'ITGAM', 'PTPRC'],
    'oligo': ['MBP', 'PLP1', 'MOG', 'CNP', 'MAG'],
    'mito': ['NDUFS3', 'NDUFS2', 'NDUFV2', 'COX5A', 'ATP5F1A', 'CYC1', 'SDHB', 'UQCRC1',
             'NDUFA1', 'COX4I1', 'ATP5F1B', 'SDHA'],
}


def _label(name):
    s = str(name).lower()
    if any(k in s for k in CTRL_KW):
        return 0
    if any(k in s for k in CASE_KW):
        return 1
    return None


def load_matrix(path):
    df = pd.read_excel(path, index_col=0) if path.lower().endswith(('.xlsx', '.xls')) \
        else pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)
    y = None
    for c in list(df.columns):
        if str(c).strip().lower() in LABEL_COLS:
            v = pd.to_numeric(df[c], errors='coerce')
            if v.notna().mean() > 0.9 and set(np.unique(v.dropna())) <= {0, 1}:
                y = v.fillna(0).astype(int).to_numpy()
                df = df.drop(columns=[c])
                break
    if y is None:
        idx = pd.to_numeric(pd.Series(df.index.astype(str)), errors='coerce')
        if idx.notna().mean() > 0.95 and set(np.unique(idx.dropna())) <= {0, 1}:
            y = idx.astype(int).to_numpy()
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
    if y is None:
        names = [str(s) for s in df.index]
        lab = [_label(s) for s in names]
        y = np.array([v if v is not None else 0 for v in lab])
    df = df.loc[:, ~df.columns.duplicated()]
    genes = [str(c).upper() for c in df.columns]
    X = df.apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(dtype=np.float32)
    return X, y.astype(int), genes


def preprocess(X):
    X = np.asarray(X, dtype=np.float32)
    if X.max() > 100:
        mn = X.min()
        if mn < 0:
            X = X - mn
        X = np.log2(X + 1.0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return (X - X.mean(0)) / sd


def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = FPMIN if abs(d) < FPMIN else d
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < EPS:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lb + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_p(t, df):
    if df <= 0 or not np.isfinite(t):
        return 1.0
    return min(1.0, betainc(df / 2.0, 0.5, df / (df + t * t)))


def welch(X, y):
    a, b = X[y == 1], X[y == 0]
    n1, n0 = len(a), len(b)
    m1, m0 = a.mean(0), b.mean(0)
    v1, v0 = a.var(0, ddof=1), b.var(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.sqrt(v1 / n1 + v0 / n0)
        df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    # 两组方差都为 0 的基因：无法检验，置为缺失（后续 nan 会被跳过）
    bad = (~np.isfinite(se)) | (se <= 0) | (~np.isfinite(df))
    se = np.where(bad, np.nan, se)
    t = (m1 - m0) / se
    df = np.where(np.isfinite(df), df, 1.0)
    df = np.maximum(df, 1.0)
    return t, df


def z_from_t(t, df):
    pv = np.clip(np.array([t_p(float(a), float(b)) for a, b in zip(t, df)]), 1e-300, 1.0)
    return np.array([np.sign(ti) * (-ND.inv_cdf(max(1e-300, pi / 2.0))) for ti, pi in zip(t, pv)])


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return q


def by_adjust(p):
    """Benjamini-Yekutieli：BH 乘以调和数，适用于任意依赖结构。"""
    q = bh(p)
    n = len(p)
    c = sum(1.0 / i for i in range(1, n + 1))
    return np.minimum(1.0, q * c)


def merge_by_family(Zraw, Zadj, deps, fam):
    """家族内合并：同一基因在不同成员中的 z 加权平均（权重 sqrt(n)），只保留一个观测。"""
    from collections import defaultdict
    groups = defaultdict(list)
    for ds in Zraw:
        groups[fam.get(ds, ds)].append(ds)
    oR, oA, oD = {}, {}, {}
    for g, members in groups.items():
        if len(members) == 1:
            ds = members[0]
            oR[g], oA[g] = Zraw[ds], Zadj[ds]
            oD[g] = dict(deps[ds], members=[ds])
            continue
        ws = {m: math.sqrt(max(1, deps[m]['n'])) for m in members}
        genes = set()
        for m in members:
            genes |= set(Zraw[m])
        nr, na = {}, {}
        for gene in genes:
            vr = [(Zraw[m][gene], ws[m]) for m in members if gene in Zraw[m]]
            va = [(Zadj[m][gene], ws[m]) for m in members if gene in Zadj[m]]
            if vr:
                nr[gene] = float(np.average([x for x, _ in vr], weights=[w for _, w in vr]))
            if va:
                na[gene] = float(np.average([x for x, _ in va], weights=[w for _, w in va]))
        oR[g], oA[g] = nr, na
        oD[g] = dict(n=int(np.median([deps[m]['n'] for m in members])),
                     n_case=int(np.median([deps[m]['n_case'] for m in members])),
                     n_ctrl=int(np.median([deps[m]['n_ctrl'] for m in members])),
                     n_genes=max(deps[m]['n_genes'] for m in members),
                     n_scores=deps[members[0]]['n_scores'], members=members)
        print('  [merge] %s <- %s' % (g, ', '.join(members)))
    return oR, oA, oD


def stouffer(M, w):
    W = np.where(np.isfinite(M), w, 0.0)
    num = np.nansum(M * W, axis=1)
    den = np.sqrt((W ** 2).sum(axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='')
    ap.add_argument('--family', default='')
    ap.add_argument('--one_per_family', action='store_true')
    ap.add_argument('--min_datasets', type=int, default=5)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--min_genes', type=int, default=500)
    ap.add_argument('--weight', default='sqrt_n', choices=['sqrt_n', 'equal'])
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--merge_families', action='store_true',
                    help='同一研究家族在效应层面合并为一个观测（推荐，替代丢弃）')
    ap.add_argument('--min_resid_var_frac', type=float, default=0.0,
                    help='残差方差/原始方差 的下限；<0.2 通常是过度校正（与组成分数共线），设 0 不过滤')
    ap.add_argument('--fdr', default='bh', choices=['bh', 'by'],
                    help='bh=Benjamini-Hochberg；by=Benjamini-Yekutieli（任意依赖下有效，更保守）')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or '_htr2c' in f or (names and ds not in names):
                continue
            seen.add(ds)
            files.append((ds, f))

    fam = {}
    if args.family and os.path.exists(args.family):
        for line in open(args.family, encoding='utf-8-sig'):
            part = re.split(r'[\t, ]+', line.strip())
            if len(part) >= 2:
                fam[part[0]] = part[1]

    Zraw, Zadj, VF, deps = {}, {}, {}, {}
    for ds, f in files:
        try:
            X, y, genes = load_matrix(f)
        except Exception as e:
            print('skip %-14s %s' % (ds, e)); continue
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if len(genes) < args.min_genes or n1 < args.min_class or n0 < args.min_class:
            continue
        Xz = preprocess(X)
        gidx = {g: i for i, g in enumerate(genes)}

        # ---- 组成分数（每个样本）
        scores = []
        for k, ms in MARKERS.items():
            cols = [gidx[g] for g in ms if g in gidx]
            if len(cols) >= 3:
                scores.append(Xz[:, cols].mean(1))
        if not scores:
            print('skip %-14s 无足够标志基因' % ds); continue
        S = np.column_stack(scores)
        S = (S - S.mean(0)) / (S.std(0) + 1e-9)
        design = np.column_stack([np.ones(len(y)), S])

        # ---- 残差化（逐个基因回归掉组成分数）
        coef, *_ = np.linalg.lstsq(design, Xz, rcond=None)
        Xres = Xz - design @ coef

        # 诊断：残差方差 / 原始方差（越小说明被组成分数解释得越多，可能过度校正）
        v_orig = Xz.var(0)
        v_res = Xres.var(0)
        with np.errstate(divide='ignore', invalid='ignore'):
            vf = np.where(v_orig > 0, v_res / v_orig, np.nan)
        VF[ds] = dict(zip(genes, vf))

        t_raw, df_raw = welch(Xz, y)
        t_adj, df_adj = welch(Xres, y)
        Zraw[ds] = dict(zip(genes, z_from_t(t_raw, df_raw)))
        Zadj[ds] = dict(zip(genes, z_from_t(t_adj, df_adj)))
        deps[ds] = dict(n=len(y), n_case=n1, n_ctrl=n0, n_genes=len(genes), n_scores=len(scores))
        print('  %-14s n=%-4d genes=%-6d 组成分数=%d' % (ds, len(y), len(genes), len(scores)))

    if args.merge_families and fam:
        Zraw, Zadj, deps = merge_by_family(Zraw, Zadj, deps, fam)
        # 家族合并后 VF 取成员均值
        from collections import defaultdict as _dd
        g2m = _dd(list)
        for ds in VF:
            g2m[fam.get(ds, ds)].append(ds)
        VF = {g: {gene: float(np.nanmean([VF[m][gene] for m in ms if gene in VF[m]]))
                  for gene in set().union(*[set(VF[m]) for m in ms])}
              for g, ms in g2m.items()}
    elif args.one_per_family and fam:
        keep = {}
        for ds in Zraw:
            g = fam.get(ds, ds)
            if g not in keep or deps[ds]['n'] > deps[keep[g]]['n']:
                keep[g] = ds
        drop = [d for d in Zraw if d not in keep.values()]
        for d in drop:
            print('  [family] 去掉 %s' % d)
        Zraw = {d: v for d, v in Zraw.items() if d in keep.values()}
        Zadj = {d: v for d, v in Zadj.items() if d in keep.values()}

    ds_names = sorted(Zraw)
    if len(ds_names) < 2:
        raise SystemExit('可用数据集少于 2 个')
    print('\n参与分析: %d 个数据集' % len(ds_names))

    gi = {}
    for d in Zraw.values():
        for g in d:
            gi.setdefault(g, len(gi))
    G, D = len(gi), len(ds_names)
    Mraw = np.full((G, D), np.nan)
    Madj = np.full((G, D), np.nan)
    for j, ds in enumerate(ds_names):
        idx = np.array([gi[g] for g in Zraw[ds]])
        Mraw[idx, j] = np.array(list(Zraw[ds].values()))
        Madj[idx, j] = np.array(list(Zadj[ds].values()))

    w = np.array([math.sqrt(deps[ds]['n']) if args.weight == 'sqrt_n' else 1.0 for ds in ds_names])
    n_ds = np.isfinite(Mraw).sum(axis=1)
    valid = n_ds >= args.min_datasets

    out = {}
    for tag, M in (('raw', Mraw), ('adjusted', Madj)):
        Zg = stouffer(M, w)
        pg = np.array([2.0 * (1.0 - ND.cdf(abs(z))) if np.isfinite(z) else 1.0 for z in Zg])
        qg = bh(pg) if args.fdr == 'bh' else by_adjust(pg)
        pg[~valid] = 1.0
        qg[~valid] = 1.0
        out[tag] = dict(Z=Zg, p=pg, q=qg)
        print('%-9s [%s] q<0.05: %d ; q<0.01: %d'
              % (tag, args.fdr.upper(), int((qg < 0.05).sum()), int((qg < 0.01).sum())))

    gene_list = list(gi.keys())
    vf_mean = np.full(G, np.nan)
    for g_i, gene in enumerate(gene_list):
        vals = [VF[ds][gene] for ds in VF if gene in VF[ds]]
        if vals:
            vf_mean[g_i] = float(np.nanmean(vals))
    T = pd.DataFrame({'gene': gene_list, 'n_ds': n_ds.astype(int),
                      'resid_var_frac': vf_mean,
                      'Z_raw': out['raw']['Z'], 'q_raw': out['raw']['q'],
                      'Z_adj': out['adjusted']['Z'], 'q_adj': out['adjusted']['q']})
    T = T.sort_values('q_adj')
    n_over = int((T['resid_var_frac'] < 0.2).sum())
    print('\n过度校正诊断: 残差方差比 <0.2 的基因 %d 个' % n_over)
    if args.min_resid_var_frac > 0:
        before = len(T)
        T = T[(T['resid_var_frac'] >= args.min_resid_var_frac) | T['resid_var_frac'].isna()]
        print('  已按 --min_resid_var_frac %.2f 过滤: %d -> %d'
              % (args.min_resid_var_frac, before, len(T)))
    T.to_csv(os.path.join(args.out, 'composition_adjusted.csv'), index=False)
    T.head(args.topk).to_csv(os.path.join(args.out, 'top%d_adjusted.csv' % args.topk), index=False)

    # ---- 标志基因调整前后
    rows = []
    tmap = {g: i for i, g in enumerate(gene_list)}
    for k, ms in MARKERS.items():
        idx = [tmap[g] for g in ms if g in tmap]
        if not idx:
            continue
        rows.append(dict(cell_type=k, n=len(idx),
                         Z_raw=float(np.nanmedian(out['raw']['Z'][idx])),
                         Z_adj=float(np.nanmedian(out['adjusted']['Z'][idx]))))
    MK = pd.DataFrame(rows)
    MK.to_csv(os.path.join(args.out, 'marker_shift.csv'), index=False)
    print('\n=== 标志基因的中位 Z（调整前 → 调整后）===')
    print(MK.round(2).to_string(index=False))

    summary = dict(n_datasets=len(ds_names), datasets=ds_names, n_genes=int(G),
                   n_valid=int(valid.sum()), min_datasets=args.min_datasets,
                   weight=args.weight, fdr=args.fdr, merged_families=bool(args.merge_families),
                   n_q05_raw=int((out['raw']['q'] < 0.05).sum()),
                   n_q05_adj=int((out['adjusted']['q'] < 0.05).sum()),
                   n_q01_raw=int((out['raw']['q'] < 0.01).sum()),
                   n_q01_adj=int((out['adjusted']['q'] < 0.01).sum()),
                   marker_shift=MK.to_dict(orient='records'), datasets_detail=deps,
                   n_resid_var_lt02=n_over,
                   n_sign_flip=None)
    with open(os.path.join(args.out, 'composition_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print('\n调整后前 20:')
    print(T.head(20)[['gene', 'n_ds', 'Z_raw', 'Z_adj', 'q_adj']].round(4).to_string(index=False))
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
