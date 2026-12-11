#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
30_ad_vs_aging.py — AD 特异 vs 年龄共有基因

思路
----
AD 组（人类，AD vs control）与 aging 组（小鼠，young vs old）用完全相同的模型配置训练。
两组各自的基因重要性经 log1p + 组内 z 标准化后按数据集平均，得到

    Z_AD(g)     —— 该基因在 AD 对比中的平均重要性
    Z_aging(g)  —— 该基因在衰老对比中的平均重要性
    Δ(g) = Z_AD(g) − Z_aging(g)

Δ 显著为正 = 在 AD 中更重要、在衰老中相对不重要 → **AD 特异**
Δ ≈ 0 且两者都高 = **年龄共有**

零模型
------
在每个数据集内打乱基因标签（保持缺失结构），重算 Δ，得到经验零分布与 p 值。

用法
----
    python3 30_ad_vs_aging.py \
        --human results_processed/processed_clean \
        --mouse processed_mice \
        --out results/30_ad_vs_aging --perms 500
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd


def load_group(root, min_frac=0.5):
    """返回 (基因列表, G x D 的 z 矩阵, 数据集名)"""
    # 形式 A：02_ablation_norm/per_dataset 的 Full__<ds>__seed<N>.csv
    abl = glob.glob(os.path.join(root, '*__*__seed*.csv'))
    if abl:
        pat = re.compile(r'^(?P<v>.+?)__(?P<ds>.+?)__seed(?P<s>\d+)\.csv$')
        per = {}
        for f in sorted(abl):
            m = pat.match(os.path.basename(f))
            if not m or m.group('v') != 'Full':
                continue
            df = pd.read_csv(f)
            col = 'importance' if 'importance' in df.columns else df.columns[1]
            s_ = pd.Series(df[col].astype(float).values,
                           index=df['gene'].astype(str).str.upper().values)
            s_ = s_[~s_.index.duplicated()]
            v = np.log1p(np.clip(s_.values, 0, None))
            sd = v.std()
            per[m.group('ds')] = pd.Series((v - v.mean()) / sd if sd > 0 else np.zeros_like(v),
                                           index=s_.index)
        if not per:
            raise SystemExit('%s 中有 __seed 文件但没有 Full 变体' % root)
        genes = sorted(set().union(*[set(x.index) for x in per.values()]))
        idx = {g: i for i, g in enumerate(genes)}
        names = sorted(per)
        M = np.full((len(genes), len(names)), np.nan, dtype=np.float32)
        for j, ds in enumerate(names):
            x = per[ds]
            M[[idx[g] for g in x.index], j] = x.values
        print('  从 Full__*.csv 读取 %d 个数据集' % len(names))
        return genes, M, names

    def dir_ok(d):
        return (os.path.exists(os.path.join(d, 'importance.csv')) or
                (os.path.exists(os.path.join(d, 'W.npy')) and
                 os.path.exists(os.path.join(d, 'Z.npy')) and
                 os.path.exists(os.path.join(d, 'genes.txt'))))

    dirs = [d for d in sorted(glob.glob(os.path.join(root, '*')))
            if os.path.isdir(d) and dir_ok(d)]
    if not dirs:
        have = sorted(os.path.basename(x) for x in glob.glob(os.path.join(root, '*')))[:10]
        raise SystemExit('%s 下没有可用的 <dataset>/（需要 importance.csv，'
                         '或 W.npy+Z.npy+y.npy+genes.txt）。目录内容示例: %s'
                         % (root, have))
    per = {}
    n_recomputed = 0
    for d in dirs:
        fimp = os.path.join(d, 'importance.csv')
        if os.path.exists(fimp):
            df = pd.read_csv(fimp)
            col = 'importance' if 'importance' in df.columns else df.columns[1]
            s = pd.Series(df[col].astype(float).values,
                          index=df['gene'].astype(str).str.upper().values)
        else:
            # 与 daelin_core.importance 相同的定义
            W = np.load(os.path.join(d, 'W.npy'))
            Z = np.load(os.path.join(d, 'Z.npy'))
            y = np.load(os.path.join(d, 'y.npy')).astype(int)
            genes = [g for g in open(os.path.join(d, 'genes.txt')).read().split('\n') if g]
            try:
                from sklearn.ensemble import RandomForestClassifier
            except Exception as e:
                raise SystemExit('需要 scikit-learn 才能重算 importance: %s' % e)
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(Z, y)
            imp = (np.abs(W) * rf.feature_importances_[None, :]).sum(axis=1)
            s = pd.Series(imp, index=[g.upper() for g in genes])
            n_recomputed += 1
        s = s[~s.index.duplicated()]
        v = np.log1p(np.clip(s.values, 0, None))
        sd = v.std()
        z = (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)
        per[os.path.basename(d)] = pd.Series(z, index=s.index)
    genes = sorted(set().union(*[set(s.index) for s in per.values()]))
    idx = {g: i for i, g in enumerate(genes)}
    names = sorted(per)
    M = np.full((len(genes), len(names)), np.nan, dtype=np.float32)
    for j, ds in enumerate(names):
        s = per[ds]
        M[[idx[g] for g in s.index], j] = s.values
    if n_recomputed:
        print('  其中 %d 个数据集的 importance 由 W/Z/y 重算' % n_recomputed)
    return genes, M, names


def mean_z(M, min_frac=0.5):
    cnt = np.sum(~np.isnan(M), axis=1)
    need = max(2, int(math.ceil(min_frac * M.shape[1])))
    tot = np.nansum(M, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        avg = tot / cnt
    avg[cnt < need] = np.nan
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--human', required=True)
    ap.add_argument('--mouse', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--perms', type=int, default=500)
    ap.add_argument('--min_frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    gh, Mh, nh = load_group(args.human, args.min_frac)
    gm, Mm, nm = load_group(args.mouse, args.min_frac)
    print('AD 组: %d 个数据集, %d 个基因' % (len(nh), len(gh)))
    print('aging 组: %d 个数据集, %d 个基因' % (len(nm), len(gm)))

    zh = pd.Series(mean_z(Mh, args.min_frac), index=gh).dropna()
    zm = pd.Series(mean_z(Mm, args.min_frac), index=gm).dropna()
    common = zh.index.intersection(zm.index)
    print('两组共有基因: %d' % len(common))

    d = pd.DataFrame({'z_ad': zh.loc[common], 'z_aging': zm.loc[common]})
    d['delta'] = d['z_ad'] - d['z_aging']

    # 零模型：把两组的列内数值各自打乱，重算 Δ（只保留同一批基因）
    obs = d['delta'].values
    null_means = np.empty(args.perms)
    for b in range(args.perms):
        H = Mh.copy()
        for j in range(H.shape[1]):
            col = H[:, j]
            pos = np.where(~np.isnan(col))[0]
            v = col[pos].copy()
            rng.shuffle(v)
            col[pos] = v
            H[:, j] = col
        M = Mm.copy()
        for j in range(M.shape[1]):
            col = M[:, j]
            pos = np.where(~np.isnan(col))[0]
            v = col[pos].copy()
            rng.shuffle(v)
            col[pos] = v
            M[:, j] = col
        a = pd.Series(mean_z(H, args.min_frac), index=gh).dropna()
        c = pd.Series(mean_z(M, args.min_frac), index=gm).dropna()
        cc = a.index.intersection(c.index).intersection(common)
        null_means[b] = float((a.loc[cc] - c.loc[cc]).mean())
        if (b + 1) % 100 == 0:
            print('  置换 %d/%d' % (b + 1, args.perms))

    mu, sd = float(null_means.mean()), float(null_means.std(ddof=1))
    print('零模型 Δ 均值: %.4f ± %.4f ; 观测 Δ 均值: %.4f' % (mu, sd, float(obs.mean())))

    # 每个基因的经验 p（单侧，Δ 偏大）
    zs = (obs - mu) / sd if sd > 0 else np.zeros_like(obs)
    d['delta_z'] = zs
    d = d.sort_values('delta', ascending=False)
    d.to_csv(os.path.join(args.out, 'ad_vs_aging.csv'), encoding='utf-8-sig')

    # 分类
    q_ad = d['z_ad'].quantile(0.9)
    q_ag = d['z_aging'].quantile(0.9)
    ad_specific = d[(d['z_ad'] >= q_ad) & (d['z_aging'] < d['z_aging'].median())]
    shared = d[(d['z_ad'] >= q_ad) & (d['z_aging'] >= q_ag)]
    summary = dict(n_human_datasets=len(nh), n_mouse_datasets=len(nm),
                   n_common_genes=int(len(d)),
                   null_delta_mean=round(mu, 4), null_delta_sd=round(sd, 4),
                   observed_delta_mean=round(float(obs.mean()), 4),
                   corr_z_ad_z_aging=round(float(d['z_ad'].corr(d['z_aging'])), 4),
                   n_ad_specific=int(len(ad_specific)), n_age_shared=int(len(shared)),
                   top_ad_specific=ad_specific.head(50)['z_ad'].index.tolist(),
                   top_shared=shared.head(50)['z_ad'].index.tolist())
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print('\n两类基因:')
    print('  AD 特异（AD 高、衰老不高）: %d 个' % len(ad_specific))
    print('  年龄共有（两组都高）      : %d 个' % len(shared))
    print('  AD 与 aging 的 Z 相关     : %.3f' % summary['corr_z_ad_z_aging'])
    print('\nAD 特异 top 15:', ', '.join(ad_specific.head(15).index.tolist()))
    print('年龄共有 top 15:', ', '.join(shared.head(15).index.tolist()))
    print('\n输出:', args.out)


if __name__ == '__main__':
    sys.exit(main())
