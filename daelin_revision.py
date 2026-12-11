#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
daelin_revision.py — DAE-Lin 修订版分析管线的统一入口

用法
----
    python daelin_revision.py list                 # 列出全部阶段
    python daelin_revision.py <stage> [参数...]     # 运行某一阶段

    # 例：人类数据重训
    python daelin_revision.py retrain --input normalized_symbols --out processed_clean

每个阶段对应 scripts/ 下的一个脚本，参数原样透传；<stage> --help 可查看该阶段参数。

阶段与产出
----------
  normalize_human   13_normalize_symbols.py   探针 -> HGNC 符号（人类）
  normalize_mouse   28_normalize_mice.py      GPL/Ensembl -> 符号（小鼠）
  map_probes        07_map_probes.py          GPL 注释映射
  retrain           00_retrain_main.py        逐数据集训练（人类）
  retrain_mouse     29_retrain_mice.py        逐数据集训练（小鼠）
  cls               01_cls_concordance.py     CLS 与观测差异的一致性
  ablation          02_rerun_2x2_ablation.py  2x2 因子消融
  ablation_report   16_ablation_report.py     消融统计与作图
  permutation       03_rerun_permutation.py   标签置换（全重训练）
  multiseed         04_rerun_multiseed.py     多种子稳定性
  cv                10_importance_cv.py       LOO/5 折交叉验证重要性
  rank              08_rebuild_ranking.py     重建排序
  rra               09_rra_aggregate.py       RRA 聚合
  meta              06_meta_aggregate.py      元分析聚合
  stouffer          14_meta_stouffer.py       Welch + Stouffer + BY
  sign_test         12_observed_sign_test.py  观测符号检验
  codirection       11_codirection_validation.py  共向性验证
  composition       15_composition_adjust.py  细胞组成校正
  external          17_external_validation.py GWAS / ADNI 外部验证
  gsea              21_gsea.py                预排序 GSEA
  ppi_kegg          23_ppi_kegg.py            STRING PPI 与 KEGG 过表征
  baselines         24_baselines.py           传统基线（sparse PCA/LASSO/EN/PCA-logit）
  compare_methods   25_ranking_comparison.py  跨方法排序一致性
  lodo_null         27_lodo_null.py           置换校准的 LODO
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, 'scripts')

STAGES = {
    'normalize_human':  ('13_normalize_symbols.py',   '探针 -> HGNC 符号（人类）'),
    'normalize_mouse':  ('28_normalize_mice.py',      'GPL/Ensembl -> 符号（小鼠）'),
    'map_probes':       ('07_map_probes.py',          'GPL 注释映射'),
    'retrain':          ('00_retrain_main.py',        '逐数据集训练（人类）'),
    'retrain_mouse':    ('29_retrain_mice.py',        '逐数据集训练（小鼠）'),
    'cls':              ('01_cls_concordance.py',     'CLS 与观测差异的一致性'),
    'ablation':         ('02_rerun_2x2_ablation.py',  '2x2 因子消融'),
    'ablation_report':  ('16_ablation_report.py',     '消融统计与作图'),
    'permutation':      ('03_rerun_permutation.py',   '标签置换（全重训练）'),
    'multiseed':        ('04_rerun_multiseed.py',     '多种子稳定性'),
    'cv':               ('10_importance_cv.py',       '交叉验证重要性'),
    'rank':             ('08_rebuild_ranking.py',     '重建排序'),
    'rra':              ('09_rra_aggregate.py',       'RRA 聚合'),
    'meta':             ('06_meta_aggregate.py',      '元分析聚合'),
    'stouffer':         ('14_meta_stouffer.py',       'Welch + Stouffer + BY'),
    'sign_test':        ('12_observed_sign_test.py',  '观测符号检验'),
    'codirection':      ('11_codirection_validation.py', '共向性验证'),
    'composition':      ('15_composition_adjust.py',  '细胞组成校正'),
    'external':         ('17_external_validation.py', 'GWAS / ADNI 外部验证'),
    'gsea':             ('21_gsea.py',                '预排序 GSEA'),
    'ppi_kegg':         ('23_ppi_kegg.py',            'STRING PPI 与 KEGG'),
    'baselines':        ('24_baselines.py',           '传统基线方法'),
    'compare_methods':  ('25_ranking_comparison.py',  '跨方法排序一致性'),
    'lodo_null':        ('27_lodo_null.py',           '置换校准的 LODO'),
}


def show_list():
    print('%-18s %-30s %s' % ('stage', 'script', 'purpose'))
    print('-' * 88)
    for k, (script, desc) in STAGES.items():
        print('%-18s %-30s %s' % (k, script, desc))


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help', 'list'):
        show_list()
        print('\n用法: python daelin_revision.py <stage> [参数...]')
        return 0
    stage = sys.argv[1]
    if stage not in STAGES:
        print('未知阶段: %s\n' % stage)
        show_list()
        return 2
    script = os.path.join(SCRIPTS, STAGES[stage][0])
    if not os.path.exists(script):
        print('脚本不存在: %s' % script)
        return 2
    cmd = [sys.executable, script] + sys.argv[2:]
    print('[%s] %s' % (stage, ' '.join(cmd)))
    return subprocess.call(cmd)


if __name__ == '__main__':
    sys.exit(main())
