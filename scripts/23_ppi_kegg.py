#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
23_ppi_kegg.py — KEGG 过表征分析与 STRING PPI 网络

回答的审稿意见
--------------
  R2-7：KEGG 百分比不是整数 -> 改为报告整数计数与超几何/Fisher 检验、BH 校正
  R3-10：27 个 PPI 候选如何选出 -> 给出可复现的筛选规则（STRING 度数 + 与 KEGG AD
         通路基因直接相连）

两种模式
--------
  --mode kegg
      对 top-K 基因做过表征分析（gseapy.enrichr，KEGG_2021_Human），背景为排序中出现的
      全部基因；同时单独检验与 KEGG AD 通路（hsa05010）的重叠（超几何检验）。

  --mode ppi
      把 top-K 基因提交给 STRING API，取 required_score 以上的边，计算网络内度数，
      并标记"与 KEGG AD 通路基因直接相连"的节点。

用法
----
    # KEGG
    python3 23_ppi_kegg.py --mode kegg --ranking results/09_rra/rra_ranking.csv \
        --topk 500 --out results/23_kegg --background_mode ranking

    # PPI（需要联网访问 string-db.org）
    python3 23_ppi_kegg.py --mode ppi --ranking results/09_rra/rra_ranking.csv \
        --topk 500 --out results/23_ppi --score 400 \
        --ad_pathway Code/hsa05010.csv

    # PPI 离线：先用浏览器/curl 下载 STRING 网络表，再 --string_tsv
"""
import argparse
import io
import json
import math
import os
import re
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

try:
    import gseapy
    HAS_GSEAPY = True
except Exception:
    HAS_GSEAPY = False

STRING_URL = 'https://string-db.org/api/tsv/network'
GENE_RE = re.compile(r'^[A-Z][A-Z0-9\-]{1,14}$')


def load_top(path, topk, score_col=''):
    df = pd.read_csv(path)
    gcol = next((c for c in df.columns if c.lower() in ('gene', 'symbol', 'gene_symbol')), df.columns[0])
    df[gcol] = df[gcol].astype(str).str.strip().str.upper()
    if 'rank' in df.columns:
        df = df.sort_values('rank')
    elif 'beta' in df.columns:
        df = df.sort_values(['beta', 'k'] if 'k' in df.columns else 'beta', ascending=True)
    elif score_col and score_col in df.columns:
        df = df.sort_values(score_col, ascending=False)
    genes = df[gcol].dropna().tolist()
    seen, out = set(), []
    for g in genes:
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out[:topk], out


def read_ad_pathway(path):
    if not path or not os.path.exists(path):
        print('未提供 KEGG AD 通路文件，跳过通路注释')
        return set()
    genes = set()
    # 优先按带 gene 列的表格读取（KEGG 导出常见格式：gene,description,KO）
    try:
        df = pd.read_csv(path, nrows=5000)
        col = next((c for c in df.columns if str(c).strip().lower() in ('gene', 'symbol', 'gene_symbol')), None)
        if col is not None:
            for v in df[col].dropna().astype(str):
                v = v.strip().upper()
                if GENE_RE.match(v):
                    genes.add(v)
            if genes:
                print('KEGG 通路文件按 gene 列解析: %d 个基因' % len(genes))
                return genes
    except Exception:
        pass
    for line in open(path, encoding='utf-8', errors='replace'):
        for tok in re.split(r'[,\t;|]', line):
            tok = tok.strip().upper()
            if GENE_RE.match(tok):
                genes.add(tok)
    return genes


def hypergeom_tail(k, n, K, N):
    """P(X >= k)，超几何分布尾概率（对数形式，避免溢出）。"""
    from math import lgamma, exp, log

    def lcomb(a, b):
        if b < 0 or b > a:
            return -math.inf
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)

    total = lcomb(N, n)
    s = 0.0
    for x in range(k, min(n, K) + 1):
        s += exp(lcomb(K, x) + lcomb(N - K, n - x) - total)
    return min(1.0, s)


# ------------------------------------------------------------------ KEGG
def run_kegg(top, all_genes, ad_genes, out, gene_sets):
    os.makedirs(out, exist_ok=True)
    rows = []

    # 1) 与 KEGG AD 通路的直接重叠
    if ad_genes:
        bg = set(all_genes) & (ad_genes | set(top)) | set(all_genes)
        bg = set(all_genes)
        K = len(ad_genes & bg)
        k = len(set(top) & ad_genes)
        n = len(top)
        N = len(bg)
        p = hypergeom_tail(k, n, K, N)
        exp = n * K / N if N else np.nan
        rows.append(dict(analysis='KEGG_AD_pathway_overlap', term='hsa05010 Alzheimer disease',
                         overlap=k, n_top=n, n_pathway_in_bg=K, background=N,
                         expected=round(exp, 2), fold=round(k / exp, 3) if exp else np.nan,
                         p_hypergeom=p))
        print('KEGG AD 通路: 重叠 %d / %d（背景中通路基因 %d，期望 %.2f，fold %.2f，p=%.4g）'
              % (k, n, K, exp, (k / exp if exp else np.nan), p))

    # 2) 全 KEGG 过表征（gseapy）
    if HAS_GSEAPY and gene_sets:
        try:
            res = gseapy.enrichr(gene_list=top, gene_sets=gene_sets.split(','),
                                 background=list(all_genes), outdir=None, no_plot=True)
            df = res.results.copy()
            df.columns = [str(c).strip() for c in df.columns]
            ren = {'Term': 'term', 'Overlap': 'overlap_str', 'P-value': 'p',
                   'Adjusted P-value': 'fdr_q', 'Odds Ratio': 'odds_ratio',
                   'Combined Score': 'combined_score', 'Genes': 'genes'}
            df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
            if 'overlap_str' in df.columns:
                df['overlap'] = df['overlap_str'].astype(str).str.split('/').str[0].astype(int)
                df['set_size'] = df['overlap_str'].astype(str).str.split('/').str[1].astype(int)
            for c in ('p', 'fdr_q', 'odds_ratio', 'combined_score'):
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors='coerce')
            df['analysis'] = 'gseapy_enrichr'
            df = df.sort_values('fdr_q' if 'fdr_q' in df.columns else 'p')
            df.to_csv(os.path.join(out, 'kegg_enrichr_full.csv'), index=False)
            n_sig = int((df['fdr_q'] < 0.05).sum()) if 'fdr_q' in df.columns else 0
            print('KEGG 过表征: %d 个条目，FDR<0.05 有 %d 个' % (len(df), n_sig))
            if n_sig:
                print(df[df['fdr_q'] < 0.05].head(15)[['term', 'overlap_str', 'p', 'fdr_q']].to_string(index=False))
            rows_sig = df.head(50).to_dict(orient='records')
        except Exception as e:
            print('gseapy 运行失败:', e)
            rows_sig = []
    else:
        print('未安装 gseapy 或未指定 --gene_sets，跳过全 KEGG 过表征')
        rows_sig = []

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out, 'kegg_ad_pathway.csv'), index=False)
    with open(os.path.join(out, 'kegg_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(n_top=len(top), n_background=len(all_genes),
                       ad_pathway_genes=len(ad_genes), ad_pathway_rows=rows,
                       top_enrichr=rows_sig[:20]), fh, ensure_ascii=False, indent=2)
    print('\n输出:', out)


# ------------------------------------------------------------------ PPI
def fetch_string(genes, score=400, species=9606, batch=180):
    edges = []
    for i in range(0, len(genes), batch):
        chunk = genes[i:i + batch]
        q = urllib.parse.urlencode({
            'identifiers': '\r'.join(chunk),
            'species': species,
            'required_score': score,
            'caller_identity': 'dae_lin_revision',
        })
        url = STRING_URL + '?' + q
        print('  STRING 请求 %d-%d (%d 个基因)' % (i + 1, min(i + batch, len(genes)), len(chunk)))
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=180) as r:
            txt = r.read().decode('utf-8', 'replace')
        if not txt.strip() or txt.startswith('Error'):
            print('    返回异常:', txt[:200])
            continue
        df = pd.read_csv(io.StringIO(txt), sep='\t')
        edges.append(df)
    if not edges:
        return pd.DataFrame()
    return pd.concat(edges, ignore_index=True)


def run_ppi(top, ad_genes, out, score, string_tsv, species):
    os.makedirs(out, exist_ok=True)
    if string_tsv and os.path.exists(string_tsv):
        e = pd.read_csv(string_tsv, sep='\t')
        print('读取本地 STRING 表: %d 条边' % len(e))
    else:
        e = fetch_string(top, score=score, species=species)
    if e.empty:
        raise SystemExit('没有拿到 STRING 边；可用 --string_tsv 提供离线文件')
    e.to_csv(os.path.join(out, 'string_edges_raw.csv'), index=False)

    a = 'preferredName_A' if 'preferredName_A' in e.columns else e.columns[2]
    b = 'preferredName_B' if 'preferredName_B' in e.columns else e.columns[3]
    w = 'score' if 'score' in e.columns else None
    e[a] = e[a].astype(str).str.upper()
    e[b] = e[b].astype(str).str.upper()

    nodes = set(e[a]) | set(e[b])
    deg = pd.Series(0, index=sorted(nodes))
    for x in e[a]:
        deg[x] += 1
    for x in e[b]:
        deg[x] += 1

    # 与 KEGG AD 通路基因直接相连的 top 基因
    rows = []
    ad = set(ad_genes)
    for _, r in e.iterrows():
        pa, pb = r[a], r[b]
        if pa in ad and pb in top:
            rows.append((pb, pa, float(r[w]) if w else np.nan))
        elif pb in ad and pa in top:
            rows.append((pa, pb, float(r[w]) if w else np.nan))
    cand = pd.DataFrame(rows, columns=['candidate', 'ad_pathway_partner', 'string_score'])
    if not cand.empty:
        cand = cand.groupby('candidate').agg(
            n_ad_partners=('ad_pathway_partner', 'count'),
            best_score=('string_score', 'max'),
            partners=('ad_pathway_partner', lambda s: ';'.join(sorted(set(s))))).reset_index()
        cand['degree'] = cand['candidate'].map(deg).fillna(0).astype(int)
        cand = cand.sort_values(['n_ad_partners', 'best_score'], ascending=False)
    cand.to_csv(os.path.join(out, 'ppi_ad_connected_candidates.csv'), index=False)

    D = pd.DataFrame({'gene': deg.index, 'degree': deg.values}).sort_values('degree', ascending=False)
    D.to_csv(os.path.join(out, 'ppi_degree.csv'), index=False)

    print('\n网络: %d 个节点, %d 条边（STRING score >= %d）' % (len(nodes), len(e), score))
    print('与 KEGG AD 通路基因直接相连的候选: %d 个' % len(cand))
    if not cand.empty:
        print(cand.head(15).to_string(index=False))

    with open(os.path.join(out, 'ppi_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(n_query=len(top), n_nodes=len(nodes), n_edges=len(e), score=score,
                       species=species, n_ad_connected=int(len(cand)),
                       top_degree=D.head(50).to_dict(orient='records'),
                       candidates=cand.head(100).to_dict(orient='records')),
                  fh, ensure_ascii=False, indent=2)
    print('\n输出:', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['kegg', 'ppi'])
    ap.add_argument('--ranking', required=True)
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ad_pathway', default='')
    ap.add_argument('--gene_sets', default='KEGG_2021_Human')
    ap.add_argument('--score', type=int, default=400)
    ap.add_argument('--species', type=int, default=9606)
    ap.add_argument('--string_tsv', default='')
    args = ap.parse_args()

    top, allg = load_top(args.ranking, args.topk)
    ad = read_ad_pathway(args.ad_pathway)
    print('top-%d 基因 %d 个；背景 %d 个；KEGG AD 通路基因 %d 个'
          % (args.topk, len(top), len(allg), len(ad)))

    if args.mode == 'kegg':
        run_kegg(top, allg, ad, args.out, args.gene_sets)
    else:
        run_ppi(top, ad, args.out, args.score, args.string_tsv, args.species)
    return 0


if __name__ == '__main__':
    sys.exit(main())
