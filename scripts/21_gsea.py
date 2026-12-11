#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
21_gsea.py — 基于新排序的 preranked GSEA（FDR + leading edge）

回答 R1-5 / R2-A1：旧版只报 NES 与名义 p，没有 FDR 和 leading edge。

做法
----
  - 排序分数：RRA 用 -log10(beta)（越大越靠前）；其他文件用指定列
  - gseapy.prerank 跑 KEGG / GO 基因集，输出 NES、名义 p、FDR q、leading edge 基因
  - 同时给出 FDR<0.05 的子集与 leading edge 长度分布

用法
----
    python3 21_gsea.py --ranking results/09_rra/rra_ranking.csv \
        --out results/21_gsea --score neglog10beta \
        --gene_sets KEGG_2021_Human,GO_Biological_Process_2021 --perm 1000

    # 离线：指定本地 GMT
    python3 21_gsea.py --ranking ... --out ... --gmt hsa05010.gmt --perm 1000
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    import gseapy
    HAS_GSEAPY = True
except Exception:
    HAS_GSEAPY = False


def build_rank(path, score):
    df = pd.read_csv(path)
    gcol = next((c for c in df.columns if c.lower() in ('gene', 'symbol', 'gene_symbol')), df.columns[0])
    df[gcol] = df[gcol].astype(str).str.upper()

    if score == 'neglog10beta' and 'beta' in df.columns:
        s = -np.log10(np.clip(df['beta'].astype(float), 1e-300, 1.0))
    elif score == 'neglog10p':
        col = 'p' if 'p' in df.columns else ('q_bh' if 'q_bh' in df.columns else None)
        if col is None:
            raise SystemExit('没有 p/q 列')
        s = -np.log10(np.clip(df[col].astype(float), 1e-300, 1.0))
    elif score in df.columns:
        s = df[score].astype(float)
    else:
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            raise SystemExit('找不到可用作排序的数值列')
        s = df[num[0]].astype(float)
        score = num[0]
    out = pd.DataFrame({'gene': df[gcol], 'score': s}).dropna()
    out = out.groupby('gene', as_index=False)['score'].max().sort_values('score', ascending=False)
    # 打破并列：按当前名次给一个极小且唯一的偏移，避免 prerank 对并列基因随机排序
    n = len(out)
    out['score'] = out['score'].astype(float) + np.linspace(1e-6, 0.0, n)
    print('排序: %d 个基因，分数列=%s，范围 %.2f~%.2f' % (len(out), score, out['score'].min(), out['score'].max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranking', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--score', default='neglog10beta')
    ap.add_argument('--gene_sets', default='KEGG_2021_Human,GO_Biological_Process_2021')
    ap.add_argument('--gmt', default='', help='本地 GMT 文件（离线时用，逗号分隔）')
    ap.add_argument('--perm', type=int, default=1000)
    ap.add_argument('--min_size', type=int, default=15)
    ap.add_argument('--max_size', type=int, default=500)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not HAS_GSEAPY:
        raise SystemExit('需要 gseapy（服务器已安装 1.3.0）')

    rnk = build_rank(args.ranking, args.score)
    rnk.to_csv(os.path.join(args.out, 'rank_scores.csv'), index=False)

    sets = [g.strip() for g in args.gmt.split(',')] if args.gmt else \
           [g.strip() for g in args.gene_sets.split(',') if g.strip()]
    print('基因集:', sets)

    res = gseapy.prerank(rnk=rnk, gene_sets=sets, outdir=args.out, permutation_num=args.perm,
                         min_size=args.min_size, max_size=args.max_size,
                         threads=args.threads, seed=args.seed, verbose=False)
    df = res.res2d.copy()
    df.columns = [str(c).strip() for c in df.columns]

    ren = {'Term': 'term', 'ES': 'es', 'NES': 'nes', 'NOM p-val': 'p_nom',
           'FDR q-val': 'fdr_q', 'Lead_genes': 'leading_edge', 'Tag %': 'tag_pct',
           'Gene %': 'gene_pct', 'Signal': 'signal', 'Name': 'name'}
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    for c in ('nes', 'p_nom', 'fdr_q'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'leading_edge' in df.columns:
        def _count(x):
            txt = str(x).replace(';', ' ').replace(',', ' ')
            return len([t for t in txt.split() if t and t.lower() != 'nan'])
        df['n_leading_edge'] = df['leading_edge'].fillna('').apply(_count)
    df = df.sort_values('fdr_q' if 'fdr_q' in df.columns else 'nes')
    df.to_csv(os.path.join(args.out, 'gsea_full.csv'), index=False)

    sig = df[(df.get('fdr_q', pd.Series(dtype=float)) < 0.05)] if 'fdr_q' in df.columns else df.head(0)
    sig.to_csv(os.path.join(args.out, 'gsea_fdr005.csv'), index=False)

    n_sets = len(df)
    n_nom = int((df['p_nom'] < 0.05).sum()) if 'p_nom' in df.columns else 0
    n_fdr = int((df['fdr_q'] < 0.05).sum()) if 'fdr_q' in df.columns else 0
    print('\n基因集 %d 个；名义 p<0.05: %d；FDR q<0.05: %d' % (n_sets, n_nom, n_fdr))
    if n_fdr:
        print(sig[['term', 'nes', 'p_nom', 'fdr_q', 'n_leading_edge']].head(20).round(4).to_string(index=False))
    elif n_nom:
        print('（无 FDR 显著；名义显著的前 10 个）')
        print(df[df['p_nom'] < 0.05][['term', 'nes', 'p_nom', 'fdr_q', 'n_leading_edge']]
              .head(10).round(4).to_string(index=False))

    summary = dict(ranking=os.path.basename(args.ranking), score=args.score,
                   gene_sets=sets, n_sets=n_sets, perm=args.perm,
                   min_size=args.min_size, max_size=args.max_size,
                   n_nominal=int(n_nom), n_fdr05=int(n_fdr),
                   min_fdr=float(df['fdr_q'].min()) if 'fdr_q' in df.columns and len(df) else None,
                   median_leading_edge=float(df['n_leading_edge'].median()) if 'n_leading_edge' in df.columns else None)
    with open(os.path.join(args.out, 'gsea_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
