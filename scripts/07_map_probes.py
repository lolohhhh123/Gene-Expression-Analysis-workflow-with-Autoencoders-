#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_map_probes.py — 用 GEO 平台注释把探针号映射成基因符号（多格式自适应）

为什么需要
----------
部分数据集的基因 ID 是 Affymetrix 探针号（211980_at、202157_s_at…），mygene 无法可靠
映射，转换后只剩两百多个基因。正确做法是用平台注释表（GPL）里的 "Gene symbol" 列。

支持的注释来源（自动识别，不需要你告诉我格式）
----------------------------------------------
  1. GEO SOFT 的 platform table      含 !platform_table_begin ... !platform_table_end
  2. GEO annot 导出文件（.annot/.annot.gz）   纯 TSV，首行是表头（ID / Gene symbol）
  3. 本地任意 TSV/CSV         只要表头里有 ID 类和 symbol 类列
  4. gzip 压缩的以上任意一种

三种用法
--------
  # A) 探测：下载并打印前端内容 + 所有以 ! 开头的标签，判断格式
  python3 07_map_probes.py --inspect GPL96

  # B) 在本地磁盘找已下载的平台文件（不确定放哪了就用这个）
  python3 07_map_probes.py --find path/to/platforms --find path/to/data

  # C) 下载注释并映射
  python3 07_map_probes.py --fetch GPL96,GPL570 --gpl_dir gpl
  python3 07_map_probes.py --mode matrix --input DIR --out OUT \
      --gpl_dir gpl --platforms configs/platforms.txt
"""
import argparse
import glob
import gzip
import io
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

# 依次尝试的端点（前两个最可能包含表）
ENDPOINTS = [
    'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=annot&view=brief&_export=annot',
    'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=full',
    'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief',
]


# ------------------------------------------------------------------ io
def read_bytes(url_or_path, timeout=180):
    if re.match(r'^https?://', url_or_path):
        req = urllib.request.Request(url_or_path, headers={'User-Agent': 'Mozilla/5.0 (dsh)'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    else:
        with open(url_or_path, 'rb') as fh:
            data = fh.read()
    if data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    return data


def decode(data):
    for enc in ('utf-8', 'latin-1'):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode('utf-8', 'replace')


def extract_table(text):
    """从 SOFT / annot / 普通 TSV 里抽出表格文本；失败返回 None。"""
    m = re.search(r'!platform_table_begin\s*\n(.*?)\n?!platform_table_end', text, re.S)
    if m:
        return m.group(1).strip('\n'), 'platform_table'
    # annot 导出：首行是 ID<TAB>...Gene symbol...
    lines = text.splitlines()
    for i, line in enumerate(lines[:200]):
        if line.startswith('!') or not line.strip():
            continue
        low = line.lower()
        if ('id' in low or 'probe' in low) and ('symbol' in low or 'gene' in low):
            return '\n'.join(lines[i:]), 'header_line_%d' % (i + 1)
    return None, None


def inspect(target, nlines=40):
    print('\n===== 探测 %s =====' % target)
    try:
        raw = read_bytes(target)
    except Exception as e:
        print('  读取失败:', e)
        return
    text = decode(raw)
    lines = text.splitlines()
    print('  大小: %.1f MB ; 行数: %d ; 前 %d 行:' % (len(raw) / 1e6, len(lines), min(nlines, len(lines))))
    for l in lines[:nlines]:
        print('    | ' + l[:160])
    tags = sorted({l.split('=')[0].strip() for l in lines if l.startswith('!')})
    print('  以 ! 开头的标签 (%d):' % len(tags))
    print('    ' + ', '.join(tags[:30]))
    table, how = extract_table(text)
    print('  表格抽取:', ('成功（%s，%d 行）' % (how, table.count('\n') + 1)) if table else '**失败**')


def fetch_gpl(acc, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, acc + '.annot.tsv')
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print('  已存在:', dst)
        return dst
    for tpl in ENDPOINTS:
        url = tpl.format(acc=acc)
        print('  尝试', url)
        try:
            raw = read_bytes(url)
        except Exception as e:
            print('    失败:', e)
            continue
        text = decode(raw)
        table, how = extract_table(text)
        if table and len(table) > 1000:
            with open(dst, 'w', encoding='utf-8') as fh:
                fh.write(table + '\n')
            print('    OK（%s）-> %s  %.1f MB' % (how, dst, os.path.getsize(dst) / 1e6))
            return dst
        print('    该端点没有表格；返回内容前 3 行:')
        for l in text.splitlines()[:3]:
            print('      | ' + l[:120])
    print('  !! %s 全部端点都失败；请用 --inspect 看格式，或手动下载注释放到 %s' % (acc, out_dir))
    return None


def find_platform_files(roots):
    pats = ('GPL*.annot*', 'GPL*.soft*', 'GPL*.txt', 'GPL*.tsv', 'GPL*.gz',
            '*.annot', '*.annot.gz', '*.soft', '*.soft.gz')
    seen = set()
    hits = []
    for root in roots:
        for dirpath, _, files in os.walk(os.path.expanduser(root)):
            for f in files:
                if re.match(r'^GPL\d+', f, re.I) or f.lower().endswith(('.annot', '.soft', '.annot.gz', '.soft.gz')):
                    p = os.path.join(dirpath, f)
                    if p in seen:
                        continue
                    seen.add(p)
                    try:
                        sz = os.path.getsize(p)
                    except OSError:
                        continue
                    if sz < 1000:
                        continue
                    hits.append((p, sz))
    print('\n找到 %d 个候选平台文件：' % len(hits))
    for p, sz in sorted(hits, key=lambda x: -x[1])[:40]:
        info = ''
        try:
            text = decode(read_bytes(p))
            table, how = extract_table(text)
            first = table.splitlines()[0][:100] if table else ''
            info = ('表格OK(%s) 表头: %s' % (how, first)) if table else '无表格'
        except Exception as e:
            info = '读取失败 %s' % e
        print('  %8.1f MB  %-70s  %s' % (sz / 1e6, p, info))
    return hits


# ------------------------------------------------------------------ GPL 解析
def load_gpl(path):
    text = decode(read_bytes(path))
    table, how = extract_table(text)
    if not table:
        raise RuntimeError('%s 里找不到表格' % path)
    df = pd.read_csv(io.StringIO(table), sep='\t', dtype=str, on_bad_lines='skip')
    cols = {str(c).strip(): c for c in df.columns}
    idcol = None
    for cand in ('ID', 'Probe Set ID', 'Probe_Id', 'SPOT_ID', 'ID_REF'):
        if cand in cols:
            idcol = cols[cand]; break
    if idcol is None:
        idcol = df.columns[0]
    symcol = None
    for cand in ('Gene symbol', 'Gene Symbol', 'GENE_SYMBOL', 'Symbol', 'GENE', 'gene_symbol'):
        if cand in cols:
            symcol = cols[cand]; break
    if symcol is None:
        cand = [c for c in df.columns if 'symbol' in str(c).lower()]
        if not cand:
            raise RuntimeError('%s 找不到符号列；现有列: %s' % (path, list(df.columns)[:12]))
        symcol = cand[0]
    mapping = {}
    for pid, sym in zip(df[idcol], df[symcol]):
        if not isinstance(pid, str) or not isinstance(sym, str):
            continue
        sym = sym.strip()
        if not sym or sym in ('---', 'NA', 'null', 'nan'):
            continue
        parts = [s.strip().upper() for s in re.split(r'\s*(?:///|;|\|)\s*', sym) if s.strip()]
        if parts:
            mapping[pid.strip()] = parts
    uniq = {s for v in mapping.values() for s in v}
    print('  %-28s 探针 %d -> 唯一符号 %d' % (os.path.basename(path), len(mapping), len(uniq)))
    return mapping


def _ids_of(path, mode):
    try:
        if mode == 'importance':
            df = pd.read_csv(path, encoding='utf-8-sig')
            return df.iloc[:, 0].astype(str).str.strip().tolist()
        df = pd.read_excel(path, index_col=0) if path.lower().endswith(('.xlsx', '.xls')) \
            else pd.read_csv(path, index_col=0)
        axis = df.index if df.shape[0] > df.shape[1] else df.columns
        return [str(x).strip() for x in axis]
    except Exception:
        return []


def best_platform(path, maps, mode, sample=3000, min_rate=0.25):
    ids = _ids_of(path, mode)
    if not ids:
        return None
    ids = ids[:sample]
    best, best_rate = None, 0.0
    for acc, mp in maps.items():
        rate = sum(1 for i in ids if i in mp) / max(1, len(ids))
        if rate > best_rate:
            best, best_rate = acc, rate
    return best if best_rate >= min_rate else None


# ------------------------------------------------------------------ 映射
def map_importance(path, mapping, out_path, rule='max', one2many='first'):
    df = pd.read_csv(path, encoding='utf-8-sig')
    gcol = 'gene' if 'gene' in df.columns else df.columns[0]
    vcol = 'importance' if 'importance' in df.columns else df.columns[1]
    rows, hit = [], 0
    for g, v in zip(df[gcol].astype(str), df[vcol]):
        syms = mapping.get(g.strip())
        if not syms:
            continue
        hit += 1
        for s in (syms if one2many == 'all' else syms[:1]):
            rows.append((s, v))
    if not rows:
        print('    !! 0 条映射成功:', os.path.basename(path)); return None
    out = pd.DataFrame(rows, columns=['gene', 'importance'])
    out = out.groupby('gene', as_index=False)['importance'].max() if rule == 'max' \
        else out.groupby('gene', as_index=False)['importance'].mean()
    out = out.sort_values('importance', ascending=False)
    out.to_csv(out_path, index=False)
    print('    %-44s %6d/%-6d 探针 -> %5d 基因'
          % (os.path.basename(path), hit, len(df), len(out)))
    return out


def map_matrix(path, mapping, out_path, rule='max', one2many='first'):
    df = pd.read_excel(path, index_col=0) if path.lower().endswith(('.xlsx', '.xls')) \
        else pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)
    probe_in_rows = df.shape[0] > df.shape[1]
    ids = df.index.astype(str) if probe_in_rows else df.columns.astype(str)
    hit = sum(1 for i in ids if i.strip() in mapping)
    if hit < 0.1 * len(ids):
        print('    !! 映射率过低 (%.1f%%)，检查平台是否配对: %s'
              % (100 * hit / len(ids), os.path.basename(path)))
    if probe_in_rows:
        rows = {}
        for pid, row in df.iterrows():
            syms = mapping.get(str(pid).strip())
            if not syms:
                continue
            v = pd.to_numeric(row, errors='coerce').to_numpy(dtype=float)
            for s in (syms if one2many == 'all' else syms[:1]):
                rows[s] = v if s not in rows else (np.fmax(rows[s], v) if rule == 'max'
                                                   else np.nanmean([rows[s], v], axis=0))
        out = pd.DataFrame.from_dict(rows, orient='index', columns=[str(c) for c in df.columns])
    else:
        keep, names = [], []
        for c in df.columns:
            syms = mapping.get(str(c).strip())
            if not syms:
                continue
            keep.append(c)
            names.extend([c] * 0 if one2many == 'all' else [])
            names.append(syms[0] if one2many != 'all' else str(c))
        out = df[keep].T
        out.index = names[:len(keep)]
        out = out.groupby(level=0).max() if rule == 'max' else out.groupby(level=0).mean()
        out = out.T
    out.to_csv(out_path)
    print('    %-44s 探针 %d -> 基因 %d (命中 %d)'
          % (os.path.basename(path), len(ids), out.shape[1] if not probe_in_rows else out.shape[0], hit))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inspect', default='', help='GPL 号或文件路径：打印格式后退出')
    ap.add_argument('--find', nargs='*', default=[], help='在这些目录下找已下载的平台文件')
    ap.add_argument('--fetch', default='', help='逗号分隔的 GPL 号')
    ap.add_argument('--gpl_dir', default='gpl')
    ap.add_argument('--platforms', default='')
    ap.add_argument('--mode', default='importance', choices=['importance', 'matrix'])
    ap.add_argument('--input', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--rule', default='max', choices=['max', 'mean'])
    ap.add_argument('--one2many', default='first', choices=['first', 'all'])
    ap.add_argument('--infer', action='store_true')
    ap.add_argument('--auto', action='store_true',
                    help='不用 platforms.txt：逐个文件试所有已下载的 GPL，按命中率自动判定')
    args = ap.parse_args()

    if args.inspect:
        t = args.inspect
        if re.fullmatch(r'GPL\d+', t, re.I):
            t = ENDPOINTS[1].format(acc=t.upper())   # 用 full SOFT 探测
        inspect(t)
        return 0

    if args.find:
        find_platform_files(args.find)
        return 0

    if args.fetch:
        for acc in [a.strip() for a in args.fetch.split(',') if a.strip()]:
            print('下载/检查', acc)
            fetch_gpl(acc, args.gpl_dir)
        if not args.input:
            return 0

    if not args.input:
        print('需要 --input（或用 --inspect / --find / --fetch）'); return 1
    os.makedirs(args.out, exist_ok=True)

    plat = {}
    if args.platforms and os.path.exists(args.platforms):
        for line in open(args.platforms, encoding='utf-8-sig'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = re.split(r'[\t, ]+', line)
            if len(parts) >= 2:
                plat[parts[0]] = parts[1].upper()
    elif args.infer:
        plat = {'__infer__': 'GPL96,GPL570'}
    elif not args.auto:
        print('需要 --platforms、--infer 或 --auto'); return 1

    if args.auto and not plat:
        plat = {'__auto__': ''}
    needed = sorted({v for v in plat.values() if v.startswith('GPL')}) or ['GPL96', 'GPL570']
    if args.auto:
        found = sorted(glob.glob(os.path.join(args.gpl_dir, 'GPL*.annot*.tsv'))) + \
                sorted(glob.glob(os.path.join(args.gpl_dir, 'GPL*')))
        ids = []
        for f in found:
            m = re.search(r'GPL\d+', os.path.basename(f))
            if m:
                ids.append(m.group(0))
        if ids:
            needed = sorted(set(ids))
    maps = {}
    for acc in needed:
        p = os.path.join(args.gpl_dir, acc + '.annot.tsv')
        if not os.path.exists(p):
            alt = glob.glob(os.path.join(args.gpl_dir, acc + '*.tsv')) + \
                  glob.glob(os.path.join(args.gpl_dir, acc + '*.gz'))
            if alt:
                p = alt[0]
            else:
                print('  缺少注释文件 %s（先 --fetch %s，或 --find 找到后拷进 %s）'
                      % (p, acc, args.gpl_dir))
                continue
        print('载入平台', acc, '->', p)
        try:
            maps[acc] = load_gpl(p)
        except Exception as e:
            print('  解析失败:', e)
    if not maps:
        print('没有任何可用的 GPL 注释'); return 1

    files = sorted(glob.glob(os.path.join(args.input, '*.csv')) +
                   glob.glob(os.path.join(args.input, '*.xlsx')))
    if not files:
        print('输入目录没有 csv/xlsx:', args.input); return 1
    print('\n共 %d 个文件，mode=%s, rule=%s' % (len(files), args.mode, args.rule))

    for f in files:
        ds = re.sub(r'_DAE_Lin_importance$', '', os.path.splitext(os.path.basename(f))[0])
        gpl = plat.get(ds)
        if gpl is None and '__infer__' in plat:
            try:
                df = pd.read_csv(f, index_col=0)
            except Exception:
                continue
            n = df.shape[1] if df.shape[0] > df.shape[1] else df.shape[0]
            gpl = 'GPL570' if n > 40000 else ('GPL96' if 18000 < n <= 40000 else None)
        if gpl is None and args.auto:
            gpl = best_platform(f, maps, args.mode)
            if gpl:
                print('  [auto] %-12s -> %s' % (ds, gpl))
        if gpl is None or gpl not in maps:
            continue
        out_path = os.path.join(args.out, os.path.basename(f))
        print('  %-12s -> %s' % (ds, gpl))
        if args.mode == 'importance':
            map_importance(f, maps[gpl], out_path, args.rule, args.one2many)
        else:
            map_matrix(f, maps[gpl], out_path, args.rule, args.one2many)

    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
