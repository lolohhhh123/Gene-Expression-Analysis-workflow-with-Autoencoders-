#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
19_plot_permutation_forest.py — 置换检验的 forest plot（每数据集：观测 ρ vs 零分布）

设计
----
  每行一个数据集（按样本量降序）
    灰色带  = 置换零分布（0 → 95% 分位）
    灰竖线  = 零分布 95% 分位
    蓝圆点  = 观测 ρ（CLS 与观测组间差的相关）
  若观测点落在灰带右侧，说明一致性不是标签打乱能产生的。

优先用 matplotlib；没有 matplotlib 时自动退回 Pillow（服务器与本机都能跑）。

用法
----
    python3 19_plot_permutation_forest.py \
        --csv results/03_permutation_all/permutation_all.csv \
        --out figures/permutation_forest.png
"""
import argparse
import os

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except Exception:
    HAS_PIL = False


def plot_mpl(df, out, dpi=300):
    fig_h = max(3.0, 0.26 * len(df) + 1.2)
    fig, ax = plt.subplots(figsize=(6.2, fig_h))
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.add_patch(plt.Rectangle((0, yi - 0.32), max(0.0, r['null_q95']), 0.64,
                                   color='#D9D9D9', zorder=1))
        ax.plot([r['null_q95'], r['null_q95']], [yi - 0.32, yi + 0.32],
                color='#7F7F7F', lw=1.0, zorder=2)
        ax.plot([r['null_q95'], r['rho_obs']], [yi, yi], color='#2E5E8C', lw=0.8, zorder=3)
        ax.plot([r['rho_obs']], [yi], 'o', ms=5, color='#2E5E8C', zorder=4,
                mec='white', mew=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(['%s (n=%d)' % (r['dataset'], r['n']) for _, r in df.iterrows()], fontsize=7)
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.8, len(df) - 0.2)
    ax.set_xlabel('Correlation between CLS and observed group difference (rho)', fontsize=8)
    ax.axvline(0, color='black', lw=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='x', labelsize=7)
    ax.set_title('Observed agreement vs label-permutation null', fontsize=9)
    ax.plot([], [], 'o', color='#2E5E8C', ms=5, label='observed rho')
    ax.plot([], [], 's', color='#D9D9D9', ms=8, label='permutation null (0–95th pct)')
    ax.plot([], [], '|', color='#7F7F7F', ms=10, mew=1.2, label='null 95th percentile')
    ax.legend(frameon=False, fontsize=6.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def _font(size):
    for name in ('DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def plot_pil(df, out, scale=1):
    row_h = 30
    top = 62
    bottom_pad = 96
    W = 1500
    H = top + row_h * len(df) + bottom_pad
    img = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(img)
    f_lab = _font(15)
    f_tick = _font(14)
    f_title = _font(19)
    f_leg = _font(14)

    left = 250
    right = W - 40
    bottom = top + row_h * len(df) + 12

    def x_of(v):
        return left + (right - left) * (v / 1.0)

    # 轴与网格
    for t in np.arange(0, 1.01, 0.2):
        x = x_of(t)
        dr.line([(x, top - 8), (x, bottom)], fill=(225, 225, 225), width=1)
        dr.text((x, bottom + 6), '%.1f' % t, font=f_tick, fill=(60, 60, 60), anchor='ma')
    dr.line([(left, bottom), (right, bottom)], fill=(0, 0, 0), width=1)
    dr.line([(x_of(0), top - 10 * scale), (x_of(0), bottom)], fill=(0, 0, 0), width=1)

    dr.text(((left + right) / 2, 14),
            'Observed agreement vs label-permutation null', font=f_title, fill=(0, 0, 0), anchor='ma')
    dr.text(((left + right) / 2, bottom + 26),
            'Correlation between CLS and observed group difference', font=f_tick,
            fill=(40, 40, 40), anchor='ma')

    for i, (_, r) in enumerate(df.iterrows()):
        yc = top + i * row_h + row_h / 2
        dr.text((left - 14, yc), '%s (n=%d)' % (r['dataset'], r['n']),
                font=f_lab, fill=(20, 20, 20), anchor='rm')
        q95 = max(0.0, float(r['null_q95']))
        dr.rectangle([x_of(0), yc - 8, x_of(q95), yc + 8], fill=(217, 217, 217))
        dr.line([(x_of(q95), yc - 8), (x_of(q95), yc + 8)],
                fill=(127, 127, 127), width=2)
        robs = float(r['rho_obs'])
        dr.line([(x_of(q95), yc), (x_of(robs), yc)], fill=(46, 94, 140), width=2)
        rr = 5
        dr.ellipse([x_of(robs) - rr, yc - rr, x_of(robs) + rr, yc + rr],
                   fill=(46, 94, 140), outline=(255, 255, 255), width=1)

    # 图例
    ly = bottom + 48
    dr.ellipse([left, ly - 5, left + 10, ly + 5], fill=(46, 94, 140))
    dr.text((left + 16, ly), 'observed rho', font=f_leg, fill=(30, 30, 30), anchor='lm')
    dr.rectangle([left + 150, ly - 6, left + 174, ly + 6], fill=(217, 217, 217))
    dr.text((left + 180, ly), 'permutation null (0–95th pct)', font=f_leg,
            fill=(30, 30, 30), anchor='lm')
    dr.line([(left + 470, ly - 7), (left + 470, ly + 7)],
            fill=(127, 127, 127), width=2)
    dr.text((left + 480, ly), 'null 95th percentile', font=f_leg,
            fill=(30, 30, 30), anchor='lm')

    img.save(out, dpi=(300, 300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi', type=int, default=300)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    df = pd.read_csv(args.csv).sort_values('n', ascending=False).reset_index(drop=True)
    df = df[['dataset', 'n', 'rho_obs', 'null_q95']].dropna()
    if df.empty:
        raise SystemExit('没有可用数据')
    if HAS_MPL:
        plot_mpl(df, args.out, args.dpi)
        print('matplotlib ->', args.out)
    elif HAS_PIL:
        plot_pil(df, args.out)
        print('Pillow ->', args.out)
    else:
        raise SystemExit('需要 matplotlib 或 Pillow')
    print('数据集 %d 个；观测中位 %.3f；零分布 95%% 分位中位 %.3f；超出者 %d/%d'
          % (len(df), df['rho_obs'].median(), df['null_q95'].median(),
             int((df['rho_obs'] > df['null_q95']).sum()), len(df)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
