# run_all_benchmarks.py
import subprocess
import os

def run_command(cmd):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

if __name__ == "__main__":
    # 1. DAE-Lin
    #run_command("python DAE_v0.2.py --input_dir /path/to/original --output_dir ./DAE_results")
    
    # 2. LDVAE
    run_command("python run_ldvae.py --input_dir /home/hong/GAN/original --output_dir ./LDVAE_results --ktotal_file /home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv")
    
    # 3. VEGA
    run_command("python run_vega.py --input_dir /home/hong/GAN/original --output_dir ./VEGA_results --ktotal_file /home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv")
    
    # 4. 汇总表格
    # 手动收集各方法的 Jaccard 和 Spearman ρ 到论文 Table 5