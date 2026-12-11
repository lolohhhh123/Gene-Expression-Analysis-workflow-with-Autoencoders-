import pandas as pd
from scipy.stats import spearmanr

# 修改路径
Full_file = "/home/hong/GAN/DAEvsVAE/results/final_ranking_ablation_Full.csv"
CL_file = "/home/hong/GAN/DAEvsVAE/results/final_ranking_ablation_No_ClassLoss.csv"
L1_file = "/home/hong/GAN/DAEvsVAE/results/final_ranking_ablation_No_L1.csv"
kt_file = "/home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv"

Full_df = pd.read_csv(Full_file)
CL_df = pd.read_csv(CL_file)
L1_df = pd.read_csv(L1_file)
kt_df = pd.read_csv(kt_file)

Full_df['gene'] = Full_df['gene'].str.upper()
CL_df['gene'] = CL_df['gene'].str.upper()
L1_df['gene'] = L1_df['gene'].str.upper()
kt_df['Gene'] = kt_df['Gene'].str.upper()

merged_Full = pd.merge(Full_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene')
merged_CL = pd.merge(CL_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene')
merged_L1 = pd.merge(L1_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene')
rho, p = spearmanr(merged_Full['mean_Z_score'], merged_Full['kTotal'])
print(f"Full Spearman rho = {rho:.4f}, p = {p:.4e}")
rho, p = spearmanr(merged_CL['mean_Z_score'], merged_CL['kTotal'])
print(f"No ClassLoss Spearman rho = {rho:.4f}, p = {p:.4e}")
rho, p = spearmanr(merged_L1['mean_Z_score'], merged_L1['kTotal'])
print(f"No L1 Spearman rho = {rho:.4f}, p = {p:.4e}")