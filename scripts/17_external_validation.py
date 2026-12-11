#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
17_external_validation.py — 外部验证：AD GWAS 富集 + ADNI 网络中心性

对应审稿意见
------------
  R1-5 / R2-7 / R3-10：GWAS 背景必须与"实测蛋白编码基因"取交集，不能拿全基因组当背景；
                       ADNI 不能只报覆盖率，要给统计检验。
  R2-5：随机 top-K 必须用置换零分布，而不是解析近似。

两部分
------
A. GWAS 富集
   参考集 K = GWAS Catalog 里 AD 相关条目映射到的基因，与背景（排序中出现过的基因）取交集。
   背景 N = 排序文件中出现过的基因 ∩ 参考集中的蛋白编码基因。
   对每个 top-K：观测重叠 o，置换 n_perm 次随机抽 K 个背景基因得到零分布，给经验 p 与 fold enrichment。

B. ADNI 网络中心性
   读 ADNI 的 kTotal（基因在网络中的连接度），比较 top-K 与其余基因的分布（Mann–Whitney），
   并报告覆盖率（top-K 中有多少基因能在 ADNI 里找到）。

用法
----
    python3 17_external_validation.py \
        --ranking results/15_composition/composition_adjusted.csv \
        --gwas path/to/gwas-association-downloaded_2026-08-27-MONDO_0004975.tsv \
        --adni ADNI_Full_Network_Connectivity_All_Genes.csv \
        --out results/17_external --topk 100 200 500 1000 --n_perm 10000
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

try:
    from scipy.stats import fisher_exact, mannwhitneyu
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SCORE_PREF = ['q_adj', 'q_emp', 'q_bh', 'Z_adj', 'Z', 'beta', 'mean_z', 'importance', 'score']
GWAS_SEP = re.compile(r'\s*(?:,|;|\|| - )\s*')


def read_ranking(path):
    df = pd.read_csv(path)
    gcol = next((c for c in df.columns if c.lower() in ('gene', 'symbol', 'gene_symbol')), df.columns[0])
    scol = next((c for c in SCORE_PREF if c in df.columns), None)
    if scol is None:
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            raise SystemExit('排序文件里找不到数值列: %s' % list(df.columns))
        scol = num[0]
    out = df[[gcol, scol]].dropna()
    out.columns = ['gene', 'score']
    out['gene'] = out['gene'].astype(str).str.strip().str.upper()
    asc = scol.startswith('q') or scol.startswith('p')
    out = out.sort_values('score', ascending=asc).reset_index(drop=True)
    print('排序文件: %s  列=[%s, %s]  基因数=%d  方向=%s'
          % (os.path.basename(path), gcol, scol, len(out), '升序(小=好)' if asc else '降序(大=好)'))
    return out


def read_gwas(path, p_thr=5e-8):
    sep = '\t' if path.lower().endswith(('.tsv', '.txt')) else ','
    df = pd.read_csv(path, sep=sep, low_memory=False)
    cols = {c.upper(): c for c in df.columns}
    if p_thr and 'P-VALUE' in cols:
        pv = pd.to_numeric(df[cols['P-VALUE']], errors='coerce')
        before = len(df)
        df = df[pv < p_thr]
        print('GWAS 按 P < %g 过滤: %d -> %d 条' % (p_thr, before, len(df)))
    genes = set()
    for key in ('MAPPED_GENE', 'REPORTED GENE(S)', 'REPORTED GENES'):
        if key in cols:
            for v in df[cols[key]].dropna().astype(str):
                for g in GWAS_SEP.split(v):
                    g = g.strip().upper()
                    if g and g not in ('-', 'NA', 'NAN'):
                        genes.add(g)
    print('GWAS: %d 条记录 -> %d 个候选基因' % (len(df), len(genes)))
    return genes


def fisher_p(a, b, c, d):
    if HAS_SCIPY:
        return float(fisher_exact([[a, b], [c, d]], alternative='greater')[1])
    n = a + b + c + d
    if n == 0 or (a + b) == 0 or (a + c) == 0:
        return 1.0
    p1 = (a + b) / n
    p2 = (a + c) / n
    se = math.sqrt(p1 * (1 - p1) * p2 * (1 - p2) / n)
    if se == 0:
        return 1.0
    z = (a / n - p1 * p2) / se
    return float(0.5 * (1 - math.erf(z / math.sqrt(2))))


def mwu_p(x, y):
    if HAS_SCIPY:
        return float(mannwhitneyu(x, y, alternative='greater').pvalue)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return 1.0
    allv = np.concatenate([x, y])
    ranks = pd.Series(allv).rank().to_numpy()
    U = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (U - mu) / sd if sd else 0.0
    return float(0.5 * (1 - math.erf(z / math.sqrt(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranking', required=True)
    ap.add_argument('--gwas', default='')
    ap.add_argument('--adni', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', nargs='+', type=int, default=[100, 200, 500, 1000])
    ap.add_argument('--n_perm', type=int, default=10000)
    ap.add_argument('--gwas_p', type=float, default=5e-8, help='GWAS 显著性阈值；设 0 不过滤')
    ap.add_argument('--adni_perm', type=int, default=2000,
                    help='ADNI 中心性的置换零分布次数（0=关闭）')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rank = read_ranking(args.ranking)
    genes_ranked = rank['gene'].tolist()
    summary = dict(ranking_file=os.path.basename(args.ranking), n_ranked=len(rank))

    # ------------------------------------------------ A. GWAS
    if args.gwas:
        gw = read_gwas(args.gwas, args.gwas_p)
        bg = set(genes_ranked)
        gw_bg = gw & bg
        print('背景（排序基因）= %d ; 与 GWAS 的交集 K = %d (%.1f%%)'
              % (len(bg), len(gw_bg), 100 * len(gw_bg) / max(1, len(gw))))
        rows = []
        for k in args.topk:
            top = [g for g in genes_ranked[:k] if g in bg]
            o = len(set(top) & gw_bg)
            exp = len(top) * len(gw_bg) / max(1, len(bg))
            # 置换零分布
            null = np.empty(args.n_perm, dtype=int)
            bg_arr = np.array(sorted(bg))
            gw_mask = np.isin(bg_arr, list(gw_bg))
            for b in range(args.n_perm):
                idx = rng.choice(len(bg_arr), size=len(top), replace=False)
                null[b] = int(gw_mask[idx].sum())
            p_emp = float((1 + (null >= o).sum()) / (1 + args.n_perm))
            rows.append(dict(topk=k, n_in_background=len(top), observed=o, expected=round(exp, 2),
                             fold=(o / exp if exp else np.nan),
                             null_mean=float(null.mean()), null_q95=float(np.percentile(null, 95)),
                             p_perm=p_emp,
                             p_fisher=fisher_p(o, len(top) - o, len(gw_bg) - o,
                                               len(bg) - len(top) - (len(gw_bg) - o))))
            print('  top-%-5d 重叠=%-3d 期望=%.2f  fold=%.2f  置换p=%.5f  Fisher p=%.4g'
                  % (k, o, exp, (o / exp if exp else np.nan), p_emp, rows[-1]['p_fisher']))
        G = pd.DataFrame(rows)
        G.to_csv(os.path.join(args.out, 'gwas_enrichment.csv'), index=False)
        summary['gwas'] = dict(reference_size=len(gw), background=len(bg), overlap_in_background=len(gw_bg),
                               n_perm=args.n_perm, table=rows)

    # ------------------------------------------------ B. ADNI
    if args.adni:
        a = pd.read_csv(args.adni, low_memory=False)
        gcol = 'Gene' if 'Gene' in a.columns else a.columns[0]
        kcol = 'kTotal' if 'kTotal' in a.columns else next(
            (c for c in a.columns if c.lower().startswith('k')), None)
        if kcol is None:
            raise SystemExit('ADNI 文件里找不到 kTotal 列: %s' % list(a.columns))
        a = a[[gcol, kcol]].dropna()
        a[gcol] = a[gcol].astype(str).str.strip().str.upper()
        amap = dict(zip(a[gcol], a[kcol].astype(float)))
        print('\nADNI: %d 个基因有 %s' % (len(amap), kcol))
        rows = []
        for k in args.topk:
            top = [g for g in genes_ranked[:k] if g in amap]
            rest = [amap[g] for g in genes_ranked[k:] if g in amap]
            if len(top) < 5 or len(rest) < 5:
                continue
            tv = np.array([amap[g] for g in top], dtype=float)
            rv = np.array(rest, dtype=float)
            p = mwu_p(tv, rv)
            # 效应量：rank-biserial（0.5 表示无差异）
            allv = np.concatenate([tv, rv])
            ranks = pd.Series(allv).rank().to_numpy()
            n1, n2 = len(tv), len(rv)
            U = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
            rb = float(U / (n1 * n2))
            # 置换零分布：随机抽同样数量的基因
            pool = np.array(list(amap.values()), dtype=float)
            null = np.empty(args.adni_perm) if args.adni_perm > 0 else np.array([])
            for b in range(args.adni_perm):
                idx = rng.choice(len(pool), size=n1, replace=False)
                null[b] = np.median(pool[idx])
            obs_med = float(np.median(tv))
            p_perm = float((1 + (null >= obs_med).sum()) / (1 + len(null))) if len(null) else np.nan
            rows.append(dict(topk=k, n_found=len(top), coverage=len(top) / k,
                             top_median=obs_med, rest_median=float(np.median(rv)),
                             p_mwu=p, p_perm=p_perm, rank_biserial=rb,
                             null_q95=float(np.percentile(null, 95)) if len(null) else np.nan))
            print('  top-%-5d 覆盖 %d/%d (%.1f%%) 中位 kTotal=%.4f vs 背景 %.4f  '
                  'MWU p=%.4g  置换 p=%.4g  rank-biserial=%.3f'
                  % (k, len(top), k, 100 * len(top) / k, rows[-1]['top_median'],
                     rows[-1]['rest_median'], p, rows[-1]['p_perm'], rb))
        D = pd.DataFrame(rows)
        if not D.empty:
            D.to_csv(os.path.join(args.out, 'adni_centrality.csv'), index=False)
        summary['adni'] = dict(n_genes=len(amap), table=rows)

    with open(os.path.join(args.out, 'external_validation_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
