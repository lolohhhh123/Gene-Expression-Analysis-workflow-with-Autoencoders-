import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

# 您提供的数据
data = {
    'gene': ['TRPM7','TPP1','DNAJC5','UEVLD','VKORC1','LRRC23','CAMK2G','LYSMD2','TAB3','STAM2',
             'SYN3','DLGAP1','STN1','MAPT','TREH','APH1B','APEH','ME2','SYT1','PROS1','CHURC1',
             'UBAP2','GPC2','APH1A','PSEN1','LRRC34','TMED10','SEC23IP','KIF3C','ACD'],
    'AE_rank': [21386,17629,21956,3606,3167,22825,11274,6743,7319,22745,
                22631,10268,24300,13175,15029,1882,17603,16790,4054,8614,
                13893,2814,2094,28648,16807,2782,17472,5346,22404,11735],
    'DAE_rank': [1673,15273,6770,19450,19721,8875,7997,2630,8503,2682,
                 12853,15135,1945,3378,10011,14276,4885,14428,13062,19102,
                 5323,18958,19237,17895,12447,14328,13797,18112,2449,10314]
}
df_ranks = pd.DataFrame(data)

# 配对Wilcoxon检验
stat, p = wilcoxon(df_ranks['AE_rank'], df_ranks['DAE_rank'], alternative='greater')
print(f"Wilcoxon signed-rank test (AE > DAE): p = {p:.4f}")

# 绘制配对折线图
plt.figure(figsize=(12,6))
for i, row in df_ranks.iterrows():
    plt.plot([1,2], [row['AE_rank'], row['DAE_rank']], 'o-', alpha=0.5, color='gray')
plt.scatter([1]*len(df_ranks), df_ranks['AE_rank'], color='red', label='AE', zorder=5)
plt.scatter([2]*len(df_ranks), df_ranks['DAE_rank'], color='blue', label='DAE-Lin', zorder=5)
plt.xticks([1,2], ['Autoencoder', 'DAE-Lin'])
plt.ylabel('Rank (lower is better)')
plt.yscale('log')
plt.title('Comparison of 30 candidate gene ranks (lower better)')
plt.legend()
plt.tight_layout()
plt.savefig('rank_comparison_paired.png', dpi=150)
plt.show()