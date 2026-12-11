#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
22_joint_score.py — RRA（模型重要性）与 CLS 共向性（方向一致性）能否互补

问题
----
RRA 排序与共向基因集只有 8–10% 重叠，因为前者聚合的是**无方向**的 |importance| 排名，
后者是**有符号**的效应一致性。本脚本检验：把两者结合是否优于任一单独排序。

做法
----
在共同基因集上构造四种排序：
  rra         : RRA 名次（小=好）
  effect      : 组成校正后的 |Z_adj|（大=好）
  concordance : 跨数据集方向一致率 c（大=好）
  joint       : 三者名次的平均（等权）
对每种排序、每个 top-K，评估：
  - AD GWAS 富集（Fisher + 10,000 次随机基因集置换）
  - ADNI 网络中心性（中位数 + 2,000 次随机基因集置换）

用法
----
    python3 22_joint_score.py \
        --rra results/09_rra/rra_ranking.csv \
        --effect results/15_composition/composition_adjusted.csv \
        --conc results/06_meta_cv/sign_test_per_gene.csv \
        --gwas data/gwas-association-downloaded_2026-08-27-MONDO_0004975.tsv \
        --adni ~/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv \
        --out results/22_joint --topk 100 200 500 1000 --n_perm 10000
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
    from scipy.stats import fisher_exact
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def norm_rank(s, ascending):
    r = pd.Series(s).rank(ascending=ascending, method='average')
    n = len(r)
    return 1.0 - (r - 1) / max(1, n - 1)      # 1 = 最好


def read_gwas(path, p_thr=5e-8):
    sep = '\t' if path.lower().endswith(('.tsv', '.txt')) else ','
    df = pd.read_csv(path, sep=sep, low_memory=False)
    cols = {c.upper(): c for c in df.columns}
    if p_thr and 'P-VALUE' in cols:
        df = df[pd.to_numeric(df[cols['P-VALUE']], errors='coerce') < p_thr]
    genes = set()
    for key in ('MAPPED_GENE', 'REPORTED GENE(S)'):
        if key in cols:
            for v in df[cols[key]].dropna().astype(str):
                for g in re.split(r'\s*(?:,|;|\|| - )\s*', v):
                    g = g.strip().upper()
                    if g and g not in ('-', 'NA', 'NAN'):
                        genes.add(g)
    return genes


def fisher_p(a, b, c, d):
    if HAS_SCIPY:
        return float(fisher_exact([[a, b], [c, d]], alternative='greater')[1])
    n = a + b + c + d
    p1 = (a + b) / n
    p2 = (a + c) / n
    se = math.sqrt(p1 * (1 - p1) * p2 * (1 - p2) / n)
    if se == 0:
        return 1.0
    z = (a / n - p1 * p2) / se
    return float(0.5 * (1 - math.erf(z / math.sqrt(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rra', required=True)
    ap.add_argument('--effect', required=True)
    ap.add_argument('--conc', default='')
    ap.add_argument('--gwas', required=True)
    ap.add_argument('--adni', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', nargs='+', type=int, default=[100, 200, 500, 1000])
    ap.add_argument('--n_perm', type=int, default=10000)
    ap.add_argument('--adni_perm', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rra = pd.read_csv(args.rra)
    rra['gene'] = rra['gene'].astype(str).str.upper()
    eff = pd.read_csv(args.effect)
    eff['gene'] = eff['gene'].astype(str).str.upper()
    conc = None
    if args.conc and os.path.exists(args.conc):
        conc = pd.read_csv(args.conc)
        gcol = next((c for c in conc.columns if c.lower() in ('gene', 'symbol')), conc.columns[0])
        conc['gene'] = conc[gcol].astype(str).str.upper()
        conc = conc[['gene', 'concordance']].drop_duplicates('gene')

    df = rra[['gene', 'rank', 'beta']].merge(
        eff[['gene', 'Z_adj', 'q_adj']], on='gene', how='inner')
    if conc is not None:
        df = df.merge(conc, on='gene', how='left')
    else:
        df['concordance'] = np.nan
    df = df.dropna(subset=['Z_adj'])
    print('共同基因: %d（RRA %d, effect %d）' % (len(df), len(rra), len(eff)))

    df['s_rra'] = norm_rank(df['rank'], ascending=True)
    df['s_eff'] = norm_rank(df['Z_adj'].abs(), ascending=False)
    if df['concordance'].notna().any():
        df['s_conc'] = norm_rank(df['concordance'], ascending=False)
        df['s_joint'] = (df['s_rra'] + df['s_eff'] + df['s_conc']) / 3.0
    else:
        df['s_conc'] = 0.0
        df['s_joint'] = (df['s_rra'] + df['s_eff']) / 2.0
    df.to_csv(os.path.join(args.out, 'joint_scores.csv'), index=False)

    rankings = {
        'rra': df.sort_values('s_rra', ascending=False)['gene'].tolist(),
        'effect': df.sort_values('s_eff', ascending=False)['gene'].tolist(),
        'joint': df.sort_values('s_joint', ascending=False)['gene'].tolist(),
    }
    if df['concordance'].notna().any():
        rankings['concordance'] = df.sort_values('s_conc', ascending=False)['gene'].tolist()

    # 排序间一致性
    rows = []
    for a in rankings:
        for b in rankings:
            if a >= b:
                continue
            ra = pd.Series(rankings[a]).rank().to_numpy()
            rb = pd.Series(rankings[b]).rank().to_numpy()
            ra = ra - ra.mean(); rb = rb - rb.mean()
            rho = float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))
            ov = len(set(rankings[a][:500]) & set(rankings[b][:500]))
            rows.append(dict(a=a, b=b, spearman=rho, overlap_top500=ov))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, 'ranking_agreement.csv'), index=False)
    print('\n=== 排序间一致性 ===')
    print(R.round(3).to_string(index=False))

    # 背景与外部数据
    bg = set(df['gene'])
    gw = read_gwas(args.gwas)
    gw_bg = gw & bg
    print('\n背景 %d ; GWAS 交集 K=%d' % (len(bg), len(gw_bg)))
    bg_arr = np.array(sorted(bg))
    bg_index = {g: i for i, g in enumerate(bg_arr)}
    gw_mask = np.isin(bg_arr, list(gw_bg))
    k_vals = [len(gw_bg)]

    adni = pd.read_csv(args.adni, low_memory=False)
    gcol = 'Gene' if 'Gene' in adni.columns else adni.columns[0]
    kcol = 'kTotal' if 'kTotal' in adni.columns else None
    amap = dict(zip(adni[gcol].astype(str).str.upper(), adni[kcol].astype(float)))
    adni_arr = np.array([amap[g] for g in bg_arr if g in amap])
    adni_mask = np.array([g in amap for g in bg_arr])

    res = []
    for name, lst in rankings.items():
        for k in args.topk:
            top = lst[:k]
            top_idx = np.array([bg_index[g] for g in top], dtype=int)
            # GWAS
            o = int(gw_mask[top_idx].sum())
            exp = len(top) * len(gw_bg) / len(bg)
            null = np.empty(args.n_perm, dtype=int)
            for b in range(args.n_perm):
                idx = rng.choice(len(bg_arr), size=len(top), replace=False)
                null[b] = int(gw_mask[idx].sum())
            p_gwas = float((1 + (null >= o).sum()) / (1 + args.n_perm))
            # ADNI
            sel = adni_mask[top_idx]
            tv = np.array([amap[bg_arr[i]] for i in top_idx[sel]], dtype=float) if sel.any() else np.array([])
            # ADNI 参照分布用全体有 kTotal 的基因（随机抽样对照已在下面置换里体现）
            p_adni = np.nan
            if len(tv) >= 5:
                nullm = np.empty(args.adni_perm)
                pool = adni_arr
                for b in range(args.adni_perm):
                    nullm[b] = np.median(pool[rng.choice(len(pool), size=len(tv), replace=False)])
                p_adni = float((1 + (nullm >= np.median(tv)).sum()) / (1 + args.adni_perm))
            res.append(dict(method=name, topk=k, gwas_obs=o, gwas_exp=round(exp, 2),
                            gwas_fold=round(o / exp, 3) if exp else np.nan,
                            gwas_p=p_gwas,
                            adni_n=int(len(tv)),
                            adni_median=round(float(np.median(tv)), 4) if len(tv) else np.nan,
                            adni_p=p_adni))

    T = pd.DataFrame(res)
    T.to_csv(os.path.join(args.out, 'joint_evaluation.csv'), index=False)
    print('\n=== 四种排序的外部验证 ===')
    print(T.round(4).to_string(index=False))

    # 结论：联合是否优于单用
    best = {}
    for k in args.topk:
        sub = T[T['topk'] == k].set_index('method')
        if 'joint' in sub.index:
            g = sub.loc['joint', 'gwas_fold']
            a = sub.loc['joint', 'adni_median']
            ok_gwas = g >= sub['gwas_fold'].max() - 1e-9
            ok_adni = a >= sub['adni_median'].max() - 1e-9
            best[k] = dict(joint_gwas_fold=float(g), joint_adni_median=float(a),
                           best_gwas_method=sub['gwas_fold'].idxmax(),
                           best_adni_method=sub['adni_median'].idxmax(),
                           joint_is_best_gwas=bool(ok_gwas), joint_is_best_adni=bool(ok_adni))
    print('\n=== 联合 vs 单用 ===')
    for k, v in best.items():
        print('top-%-5d GWAS: joint %.2f (最佳 %s) | ADNI: joint %.3f (最佳 %s)'
              % (k, v['joint_gwas_fold'], v['best_gwas_method'],
                 v['joint_adni_median'], v['best_adni_method']))

    with open(os.path.join(args.out, 'joint_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(n_common=int(len(df)), gwas_K=len(gw_bg), n_perm=args.n_perm,
                       agreement=R.to_dict(orient='records'),
                       evaluation=res, joint_vs_single=best), fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
