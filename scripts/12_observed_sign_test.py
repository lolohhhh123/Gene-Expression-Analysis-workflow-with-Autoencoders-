#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
12_observed_sign_test.py — 全部数据集的观测效应符号检验（不依赖模型）

为什么要单独做这一步
--------------------
CLS 一致率的功效受"数据集个数"限制，而符号检验的功效随数据集数**指数增长**：
    n=15 时 c=1.0 的最小 p = 6.1e-5，过不了 2.4 万基因的多重校正；
    n=72 时 c=1.0 的最小 p ≈ 4e-22，任何校正都过得去。
因此把"方向一致性"直接建立在**观测组间差**上（不需要训练任何模型），是唯一
有可能给出基因层面 FDR 显著列表的路径。

方法
----
  每个数据集：log2（自动）+ 按基因 z-score
      Δ_g = mean(case) − mean(control)        （单位：SD）
  每个基因：k = Δ>0 的数据集数，n = 覆盖的数据集数
      p = 精确二项检验（双尾，H0: k ~ Binomial(n, 0.5)）
      q = BH
  另给：按 mean|Δ| 分层的一致率 vs 置换零分布（--n_perm > 0 时）

用法
----
    # AD 数据集（推荐先只做 AD，别混入 aging）
    python3 12_observed_sign_test.py \
        --input path/to/matrices path/to/original_matrices \
        --out results/12_sign --min_datasets 3

    # 排除同源研究家族（每个家族只留样本量最大的）
    python3 12_observed_sign_test.py --input ... --family configs/families.txt \
        --one_per_family --out results/12_sign_dedup
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from math import comb

import numpy as np
import pandas as pd

CTRL_KW = ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young',
           'non-demented', 'nondemented', 'nci']
CASE_KW = ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old', 'patient']
LABEL_COLS = ['label', 'labels', 'group', 'y', 'class', 'condition', 'diagnosis', 'status']


def _label(name):
    s = str(name).lower()
    if any(k in s for k in CTRL_KW):
        return 0
    if any(k in s for k in CASE_KW):
        return 1
    return None


def load_matrix(path):
    """返回 (X: samples x genes, y, genes)；三格式自适应，不依赖 torch。"""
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


_CACHE = {}


def binom_two_sided(k, n):
    key = (k, n)
    if key in _CACHE:
        return _CACHE[key]
    if n == 0:
        _CACHE[key] = 1.0
        return 1.0
    m = min(k, n - k)
    val = min(1.0, 2.0 * sum(comb(n, i) for i in range(0, m + 1)) / (2.0 ** n))
    _CACHE[key] = val
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='')
    ap.add_argument('--exclude', default='')
    ap.add_argument('--family', default='', help='TSV: dataset<TAB>family')
    ap.add_argument('--one_per_family', action='store_true')
    ap.add_argument('--min_datasets', type=int, default=3)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--exclude_regex', default='_htr2c',
                    help='文件名匹配该正则的跳过（默认排除 _htr2c 变体）')
    ap.add_argument('--min_genes', type=int, default=500,
                    help='少于这么多基因的文件跳过（过滤非表达矩阵）')
    ap.add_argument('--n_perm', type=int, default=0, help='>0 时做分层置换检验（较慢）')
    ap.add_argument('--n_strata', type=int, default=4)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    excl = {s.strip() for s in args.exclude.split(',') if s.strip()}

    # ---- 读入（多目录，先出现的优先）
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            print('目录不存在:', root); continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or ds in excl or (names and ds not in names):
                continue
            if args.exclude_regex and re.search(args.exclude_regex, f):
                continue
            seen.add(ds)
            files.append((ds, f))

    fam = {}
    if args.family and os.path.exists(args.family):
        for line in open(args.family, encoding='utf-8-sig'):
            part = re.split(r'[\t, ]+', line.strip())
            if len(part) >= 2:
                fam[part[0]] = part[1]

    E, deps = {}, {}
    for ds, f in files:
        try:
            X, y, genes = load_matrix(f)
        except Exception as e:
            print('skip %-14s %s' % (ds, e)); continue
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if len(genes) < args.min_genes or n1 < args.min_class or n0 < args.min_class:
            print('skip %-14s n=%d (%d/%d) genes=%d' % (ds, len(y), n1, n0, len(genes))); continue
        Xz = preprocess(X)
        E[ds] = dict(zip(genes, Xz[y == 1].mean(0) - Xz[y == 0].mean(0)))
        deps[ds] = dict(n=len(y), n_case=n1, n_ctrl=n0, n_genes=len(genes))
        print('  %-14s n=%-4d (%d/%d) genes=%d' % (ds, len(y), n1, n0, len(genes)))

    if args.one_per_family and fam:
        keep = {}
        for ds in E:
            g = fam.get(ds, ds)
            if g not in keep or deps[ds]['n'] > deps[keep[g]]['n']:
                keep[g] = ds
        drop = [d for d in E if d not in keep.values()]
        for d in drop:
            print('  [family] 去掉 %s' % d)
        E = {d: v for d, v in E.items() if d in keep.values()}

    if len(E) < 2:
        raise SystemExit('可用数据集少于 2 个')

    probe = re.compile(r'(_at$|_s_at$|_x_at$|^ILMN_|^A_\d+_|^\d+$|^ENSG|^NM_|^NR_|^XM_|^AF\d|^BC\d)')
    all_ids = set()
    for d in E.values():
        all_ids |= set(d)
    n_probe = sum(1 for g in all_ids if probe.search(g))
    frac_probe = n_probe / max(1, len(all_ids))
    print('\n[ID 体检] 并集 %d 个标识符；疑似探针/登录号 %.1f%%' % (len(all_ids), 100 * frac_probe))
    if frac_probe > 0.10 or len(all_ids) > 35000:
        print('  !! 警告：ID 空间可能不统一（人类基因约 2 万）。')
        print('     不同平台的探针号会被当成不同基因 -> 覆盖度虚低 -> 符号检验没有功效。')
        print('     请改用符号级目录（o_convert_symbol / symbol/ALL）或先用 07 映射。')
    print('\n参与分析: %d 个数据集' % len(E))

    # ---- 构建基因 × 数据集矩阵
    gi = {}
    for d in E.values():
        for g in d:
            gi.setdefault(g, len(gi))
    G, D = len(gi), len(E)
    ds_names = sorted(E)
    M = np.full((G, D), np.nan)
    for j, ds in enumerate(ds_names):
        idx = np.array([gi[g] for g in E[ds]])
        M[idx, j] = np.array(list(E[ds].values()))

    # ---- 符号检验
    s = np.sign(M)
    pos = np.nansum(s > 0, axis=1)
    neg = np.nansum(s < 0, axis=1)
    n = pos + neg
    k = np.maximum(pos, neg)
    c = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    p = np.ones(G)
    for i in range(G):
        if n[i] >= 2:
            p[i] = binom_two_sided(int(k[i]), int(n[i]))
    q = bh(p)

    valid = n >= args.min_datasets
    pv, qv = p.copy(), q.copy()
    pv[~valid] = 1.0
    qv[~valid] = 1.0

    T = pd.DataFrame({
        'gene': list(gi.keys()), 'n_ds': n.astype(int), 'k': k.astype(int),
        'concordance': c, 'mean_delta': np.nanmean(M, axis=1),
        'mean_abs_delta': np.nanmean(np.abs(M), axis=1),
        'p_sign': pv, 'q_bh': qv,
    })
    T = T.sort_values(['p_sign', 'mean_abs_delta'], ascending=[True, False])
    T.to_csv(os.path.join(args.out, 'sign_test.csv'), index=False)

    n_q05 = int((qv < 0.05).sum())
    n_q01 = int((qv < 0.01).sum())
    print('\n基因数 %d ; 覆盖>=%d 的 %d' % (G, args.min_datasets, int(valid.sum())))
    print('q<0.05: %d ; q<0.01: %d' % (n_q05, n_q01))
    print('一致率分布: c==1 占 %.1f%% ; c>=0.8 占 %.1f%%'
          % (100 * np.nanmean(c[valid] == 1), 100 * np.nanmean(c[valid] >= 0.8)))

    # 功效表
    power = []
    for nn in sorted(set(n[valid].astype(int))):
        if nn < 2:
            continue
        pmin = min(1.0, 2.0 / (2.0 ** nn))
        power.append(dict(n_datasets=nn, n_genes=int((n == nn).sum()),
                          min_p_perfect=pmin, bh_threshold_rank1=0.05 / max(1, G),
                          passable=bool(pmin < 0.05 / max(1, G))))
    P = pd.DataFrame(power)
    P.to_csv(os.path.join(args.out, 'power_by_coverage.csv'), index=False)
    print('\n功效表（完美一致时能否过 BH）:')
    print(P.to_string(index=False))
    print('（最大覆盖 = %d 个数据集；若明显小于参与数 %d，说明 ID 空间不统一）'
          % (int(n.max()) if len(n) else 0, len(E)))

    # ---- 分层置换
    extra = {}
    if args.n_perm > 0:
        mag = np.nanmean(np.abs(M), axis=1)
        qs = np.nanquantile(mag[valid], np.linspace(0, 1, args.n_strata + 1)[1:-1])
        strata = np.digitize(mag, qs)
        null = np.full((args.n_perm, args.n_strata), np.nan)
        for b in range(args.n_perm):
            # H0：方向随机（符号翻转，保留 |Δ| 与覆盖结构）
            Mp = M * rng.choice([-1, 1], size=M.shape)
            sp = np.sign(Mp)
            pp = np.nansum(sp > 0, axis=1); nn2 = np.nansum(sp < 0, axis=1)
            tot = pp + nn2
            with np.errstate(invalid='ignore', divide='ignore'):
                cp = np.maximum(pp, nn2) / tot
            for kk in range(args.n_strata):
                m = (strata == kk) & (tot >= args.min_datasets)
                if m.any():
                    null[b, kk] = np.nanmean(cp[m])
        rows = []
        for kk in range(args.n_strata):
            m = (strata == kk) & valid
            obs = float(np.nanmean(c[valid & (strata == kk)]))
            nl = null[:, kk][np.isfinite(null[:, kk])]
            rows.append(dict(stratum=kk + 1, n_genes=int(m.sum()),
                             mean_abs_delta=float(np.nanmean(mag[m])),
                             observed=obs, null_mean=float(np.nanmean(nl)),
                             excess=obs - float(np.nanmean(nl)),
                             p=float((1 + (nl >= obs).sum()) / (1 + len(nl)))))
        S = pd.DataFrame(rows)
        S.to_csv(os.path.join(args.out, 'strata_sign_flip.csv'), index=False)
        print('\n=== 按 |Δ| 分层（符号翻转零分布）===')
        print(S.round(4).to_string(index=False))
        extra['strata'] = S.to_dict(orient='records')

    summary = dict(n_datasets=len(E), datasets=ds_names, n_genes=int(G),
                   n_valid=int(valid.sum()), min_datasets=args.min_datasets,
                   n_q05=n_q05, n_q01=n_q01,
                   frac_c_eq1=float(np.nanmean(c[valid] == 1)),
                   frac_c_ge08=float(np.nanmean(c[valid] >= 0.8)),
                   datasets_detail=deps)
    summary.update(extra)
    with open(os.path.join(args.out, 'sign_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print('\n前 15:', ', '.join(T['gene'].head(15).tolist()))
    print('输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
