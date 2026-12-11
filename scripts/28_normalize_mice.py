#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
28_normalize_mice.py — 小鼠衰老数据集的基因符号归一化

处理四类标识符
--------------
  1) 小鼠符号（Copg1）        → 直接转大写（Copg1 → COPG1），便于与人类符号匹配
  2) 探针 ID（1415670_at）    → 用 GPL 平台注释的 Gene symbol 列映射
  3) Ensembl 转录本（ENSMUST…）→ mygene.info API（需联网）或本地映射表
  4) 数字/TC 等不可映射 ID     → 丢弃并报告

输出
----
  <out>/<GSE>_normalized.csv   一列基因（大写符号）+ 各样本
  <out>/normalize_report.csv   每个数据集的映射率与丢弃情况

用法
----
    python3 28_normalize_mice.py --input mice_aging --out mice_aging_norm \
        --gpl_roots /path/to/download --mygene
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

PROBE_RE = re.compile(r'^(\d+_[a-z]*_?at|\d+_at|A_\d+_P\d+|ILMN_\d+|ProbeSetID)', re.I)
ENS_RE = re.compile(r'^(ENS[A-Z]*T\d+|ENS[A-Z]*G\d+)', re.I)
SYMBOL_RE = re.compile(r'^[A-Za-z][A-Za-z0-9\-\.]*$')


# ---------------------------------------------------------------- GPL 映射
def parse_gpl(path):
    """返回 (alias_map, ordered_symbols)

    alias_map: 探针 ID / RefSeq / Ensembl 等任意标识 -> 基因符号
    ordered_symbols: 按平台行顺序的符号列表（用于纯数字行号的数据集按位置映射）
    """
    out, ordered = {}, []
    try:
        fh = open(path, encoding='utf-8', errors='replace')
    except Exception:
        return out, ordered
    in_table, cols, key_idx, sym_i = False, None, None, None
    for line in fh:
        if line.startswith('!platform_table_begin'):
            in_table = True
            continue
        if line.startswith('!platform_table_end'):
            break
        if not in_table or not line.strip():
            continue
        parts = line.rstrip('\n').split('\t')
        if cols is None:
            cols = [c.strip().lower() for c in parts]
            sym_i = None
            for cand in ('gene symbol', 'symbol', 'gene_symbol', 'gene_assignment'):
                if cand in cols:
                    sym_i = cols.index(cand)
                    break
            if sym_i is None:
                for i, c in enumerate(cols):
                    if 'symbol' in c:
                        sym_i = i
                        break
            if sym_i is None:
                return {}, []
            key_idx = [i for i, c in enumerate(cols)
                       if i != sym_i and (
                           c in ('id', 'gb_acc', 'refseq_transcript_id', 'representative public id')
                           or 'ensembl' in c or 'refseq' in c or 'gene id' in c)]
            if not key_idx:
                key_idx = [0]
            continue
        if len(parts) <= max([sym_i] + key_idx):
            continue
        sym_raw = parts[sym_i].strip().strip('"')
        sym = None
        for t in re.split(r'[;/|]', sym_raw):
            t = t.strip()
            if t and t not in ('---', 'NA', 'null'):
                sym = t
                break
        ordered.append(sym)
        if not sym:
            continue
        for i in key_idx:
            k = parts[i].strip().strip('"')
            if k and k not in ('---', 'NA', ''):
                out.setdefault(k, sym)
                # Ensembl / RefSeq 常带版本号
                out.setdefault(re.sub(r'\.\d+$', '', k), sym)
    fh.close()
    return out, ordered


def build_gpl_map(roots):
    m, ordered = {}, {}
    files = []
    for r in roots:
        files += glob.glob(os.path.join(r, '**', 'GPL*'), recursive=True)
    files = [f for f in files if os.path.isfile(f)]
    print('发现 %d 个 GPL 文件' % len(files))
    for f in files:
        base = os.path.basename(f)
        mm = re.match(r'(GPL\d+)', base)
        tag = mm.group(1) if mm else base
        sub, od = parse_gpl(f)
        if sub:
            print('  %-18s %6d 条映射, %6d 行' % (tag, len(sub), len(od)))
            for k, v in sub.items():
                m.setdefault(k, v)
        if od:
            ordered[tag] = od
    return m, ordered


def resolve_chain(key, alias, max_hops=4):
    """沿别名表逐跳解析，直到值不再是标识符或达到上限。"""
    seen = set()
    cur = key
    for _ in range(max_hops):
        if cur not in alias or cur in seen:
            break
        seen.add(cur)
        nxt = alias[cur]
        if nxt == cur:
            break
        cur = nxt
        if not re.match(r'^(ENS[A-Z]*[TG]\d|NM_|XR_|NR_|TC\d|AK\d|BC\d)', cur):
            break
    return cur


# ---------------------------------------------------------------- mygene
def _mygene_query(ids, scope, batch=800):
    """表单编码批量查询（JSON POST 会被拒绝）。"""
    import urllib.parse
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        body = urllib.parse.urlencode(
            [('q', x) for x in chunk] + [('scopes', scope),
                                         ('fields', 'symbol'),
                                         ('species', 'mouse')]).encode()
        req = urllib.request.Request('https://mygene.info/v3/query', data=body,
                                     headers={'Content-Type': 'application/x-www-form-urlencoded'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                res = json.loads(r.read().decode())
        except Exception as e:
            print('  mygene(%s) 请求失败: %s' % (scope, e))
            continue
        for hit in res if isinstance(res, list) else []:
            q = hit.get('query')
            sym = hit.get('symbol')
            if isinstance(sym, list):
                sym = sym[0] if sym else None
            if q and sym:
                out[q] = sym
        print('  mygene(%s) %d/%d' % (scope, min(i + batch, len(ids)), len(ids)))
        time.sleep(0.2)
    return out


def mygene_map(ids):
    ids = list(ids)
    ens = [i for i in ids if i.startswith('ENS')]
    ref = [i for i in ids if i.startswith(('NM_', 'XR_', 'NR_'))]
    out = {}
    if ens:
        out.update(_mygene_query(ens, 'ensembl.transcript'))
    if ref:
        out.update(_mygene_query(ref, 'refseq'))
    return out


# ---------------------------------------------------------------- 主流程
def detect_kind(ids):
    sample = [str(g).strip() for g in ids[:400]]
    n = max(1, len(sample))
    probe = sum(1 for g in sample if PROBE_RE.match(g))
    ens = sum(1 for g in sample if g.startswith('ENS'))
    ref = sum(1 for g in sample if g.startswith(('NM_', 'XR_', 'NR_')))
    sym = sum(1 for g in sample if SYMBOL_RE.match(g) and not PROBE_RE.match(g))
    if probe / n > 0.5:
        return 'probe'
    if (ens + ref) / n > 0.2:
        return 'ensembl'
    if sym / n > 0.5:
        return 'symbol'
    return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpl_roots', nargs='*', default=[])
    ap.add_argument('--gpl_cache', default='')
    ap.add_argument('--mygene', action='store_true')
    ap.add_argument('--mygene_cache', default='')
    ap.add_argument('--human_ref', default='',
                    help='人类基因符号列表（txt 每行一个，或 csv 含 gene 列），用于报告映射后的覆盖情况')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gpl, ordered = {}, {}
    # 兼容三种给出方式
    alias_tsv, ordered_tsv = '', ''
    if args.gpl_cache:
        cand = [args.gpl_cache,
                args.gpl_cache + '.alias.tsv',
                os.path.splitext(args.gpl_cache)[0] + '.alias.tsv']
        for c in cand:
            if c and os.path.exists(c) and c.lower().endswith(('.tsv', '.txt')):
                alias_tsv = c
                break
        if not alias_tsv:
            # 旧格式 csv（表头 probe,symbol）
            for c in [args.gpl_cache, args.gpl_cache + '.csv']:
                if c and os.path.exists(c) and c.lower().endswith('.csv'):
                    try:
                        df = pd.read_csv(c)
                        if {'probe', 'symbol'} <= set(df.columns):
                            gpl = dict(zip(df['probe'].astype(str), df['symbol'].astype(str)))
                            print('读取旧格式 GPL 缓存: %d 条' % len(gpl))
                    except Exception as e:
                        print('旧格式缓存读取失败:', e)
                    break
        for c in [os.path.splitext(alias_tsv)[0] + '.ordered.tsv' if alias_tsv else '',
                  args.gpl_cache + '.ordered.tsv']:
            if c and os.path.exists(c):
                ordered_tsv = c
                break
    if alias_tsv and os.path.exists(alias_tsv) and not gpl:
        with open(alias_tsv, encoding='utf-8-sig') as fh:
            for line in fh:
                parts = line.rstrip('\n').split('\t')
                if len(parts) == 2 and parts[0] and not re.match(r'^\d+$', parts[0]):
                    gpl[parts[0]] = parts[1]
        if ordered_tsv and os.path.exists(ordered_tsv):
            tmp = {}
            with open(ordered_tsv, encoding='utf-8-sig') as fh:
                for line in fh:
                    parts = line.rstrip('\n').split('\t')
                    if len(parts) == 3:
                        tmp.setdefault(parts[0], []).append(parts[2] or None)
            for tag, lst in tmp.items():
                if lst:
                    ordered[tag] = lst
        print('读取 GPL 缓存: %d 条映射, %d 个平台顺序表' % (len(gpl), len(ordered)))
    elif args.gpl_roots:
        gpl, ordered = build_gpl_map(args.gpl_roots)
        if gpl and args.gpl_cache:
            cache_dir = os.path.dirname(os.path.abspath(args.gpl_cache))
            os.makedirs(cache_dir, exist_ok=True)
            with open(args.gpl_cache + '.alias.tsv', 'w', encoding='utf-8-sig') as fh:
                for k, v in gpl.items():
                    fh.write('%s\t%s\n' % (k, v))
            with open(args.gpl_cache + '.ordered.tsv', 'w', encoding='utf-8-sig') as fh:
                for tag, od in ordered.items():
                    for i, sym in enumerate(od):
                        fh.write('%s\t%d\t%s\n' % (tag, i, sym or ''))
            print('GPL 映射已缓存:', args.gpl_cache + '.alias.tsv')
    print('GPL 映射总计 %d 条\n' % len(gpl))

    human = set()
    if args.human_ref and os.path.exists(args.human_ref):
        try:
            if args.human_ref.lower().endswith('.csv'):
                hr = pd.read_csv(args.human_ref)
                col = 'gene' if 'gene' in hr.columns else hr.columns[0]
                human = {str(g).upper() for g in hr[col].dropna()}
            else:
                human = {l.strip().upper() for l in open(args.human_ref, encoding='utf-8') if l.strip()}
        except Exception as e:
            print('人类参考集读取失败:', e)
        print('人类参考基因数: %d' % len(human))

    mg = {}
    if args.mygene_cache and os.path.exists(args.mygene_cache):
        mg = pd.read_csv(args.mygene_cache).set_index('id')['symbol'].to_dict()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.input, '*_expression.csv'))):
        acc = os.path.basename(f).replace('_expression.csv', '')
        d = pd.read_csv(f, index_col=0)
        mask = pd.Series(d.index.astype(str)).str.strip().ne('').values
        d = d[mask]
        ids = [str(g).strip() for g in d.index]
        kind = detect_kind(ids)
        mapped = {}
        if kind == 'probe':
            mapped = {}
            for g in ids:
                if g in gpl:
                    v = resolve_chain(g, gpl)
                    if not re.match(r'^(ENS[A-Z]*[TG]\d|NM_|XR_|NR_|TC\d)', v):
                        mapped[g] = v
        elif kind == 'ensembl':
            # 先查 GPL 里的 Ensembl/RefSeq 别名映射（不需要联网）
            mapped = {g: gpl[g] for g in ids if g in gpl}
            if len(mapped) < 100 and args.mygene:
                if not mg:
                    need = {re.sub(r'\.\d+$', '', g) for g in ids}
                    mg = mygene_map(sorted(need))
                    if args.mygene_cache and mg:
                        pd.DataFrame(list(mg.items()), columns=['id', 'symbol']) \
                            .to_csv(args.mygene_cache, index=False, encoding='utf-8-sig')
                for g in ids:
                    key = re.sub(r'\.\d+$', '', g)
                    if g not in mapped and key in mg:
                        mapped[g] = mg[key]
        elif kind == 'symbol':
            mapped = {}
            for g in ids:
                if re.match(r'^(TC\d|ENS[A-Z]*[TG]\d|NM_|XR_|NR_|AK\d|BC\d)', g):
                    if g in gpl:
                        v = resolve_chain(g, gpl)
                        if not re.match(r'^(ENS[A-Z]*[TG]\d|NM_|XR_|NR_|TC\d)', v):
                            mapped[g] = v
                else:
                    mapped[g] = g

        # 纯数字行号：按平台顺序做位置映射
        if not mapped and ordered:
            for tag, od in ordered.items():
                if len(od) == len(ids):
                    cand = {g: od[i] for i, g in enumerate(ids) if od[i]}
                    if len(cand) > len(mapped):
                        mapped = cand
                        kind = 'positional(%s)' % tag
                    break

        if not mapped:
            rows.append(dict(dataset=acc, kind=kind, n_in=len(ids), n_mapped=0,
                             n_unique=0, rate=0.0, note='无法映射，已跳过'))
            print('%-12s %-8s 无法映射（%d 个 ID）' % (acc, kind, len(ids)))
            continue

        keep = [i for i, g in enumerate(ids) if g in mapped]
        sub = d.iloc[keep].copy()
        sub.index = [str(mapped[ids[i]]).upper() for i in keep]
        sub = sub.loc[~sub.index.isin(['', '---', 'NA'])]
        sub = sub[sub.notna().any(axis=1)]
        # 同一符号多行 -> 取均值
        if sub.index.duplicated().any():
            sub = sub.groupby(level=0).mean(numeric_only=True)
        out = os.path.join(args.out, '%s_normalized.csv' % acc)
        sub.to_csv(out, encoding='utf-8-sig')
        rate = len(sub) / max(1, len(ids))
        note = ''
        if len(sub) < 200:
            note = '映射后基因过少'
        ov = len(set(sub.index) & human) if human else -1
        rows.append(dict(dataset=acc, kind=kind, n_in=len(ids), n_mapped=len(mapped),
                         n_unique=len(sub), rate=round(rate, 3),
                         n_human_overlap=ov,
                         rate_human=round(ov / max(1, len(sub)), 3) if human else '',
                         note=note))
        print('%-12s %-8s in=%-6d mapped=%-6d unique=%-6d rate=%5.1f%%  人类重叠=%-6s %s'
              % (acc, kind, len(ids), len(mapped), len(sub), 100 * rate,
                 ov if human else '-', note))

    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(args.out, 'normalize_report.csv'), index=False, encoding='utf-8-sig')
    print('\n报告:', os.path.join(args.out, 'normalize_report.csv'))
    print(rep.to_string(index=False))


if __name__ == '__main__':
    sys.exit(main())
