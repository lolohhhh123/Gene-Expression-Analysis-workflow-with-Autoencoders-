import os
import sys
import pandas as pd
from pathlib import Path

def transpose_file(input_path, output_dir):
    """读取CSV或Excel（无标题行），转置后保存为纯数据CSV"""
    file_name = os.path.basename(input_path)
    base_name = os.path.splitext(file_name)[0]
    output_path = os.path.join(output_dir, f"{base_name}_T.csv")
    
    ext = Path(input_path).suffix.lower()
    try:
        if ext == '.csv':
            # 关键：header=None，不把任何一行当作列名
            df = pd.read_csv(input_path, header=None)
        elif ext == '.xlsx':
            # 只读第一个工作表，同样不设置标题行
            df = pd.read_excel(input_path, sheet_name=0, header=None)
        else:
            print(f"跳过不支持的文件类型: {file_name}")
            return False
    except Exception as e:
        print(f"读取文件失败 {file_name}: {e}")
        return False
    
    # 转置
    df_transposed = df.T
    
    # 保存：不写入行索引(index)，不写入列名(header)
    try:
        df_transposed.to_csv(output_path, 
                             header=False, 
                             index=False, 
                             encoding='utf-8-sig')
        print(f"成功转置并保存: {output_path}")
        return True
    except Exception as e:
        print(f"保存文件失败 {output_path}: {e}")
        return False

def main(input_dir=None):
    if input_dir is None:
        input_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    
    input_dir = os.path.abspath(input_dir)
    if not os.path.isdir(input_dir):
        print(f"错误：路径不存在或不是目录: {input_dir}")
        return
    
    # 创建 transpose 文件夹
    output_dir = os.path.join(input_dir, 'transpose')
    os.makedirs(output_dir, exist_ok=True)
    
    # 找出所有 CSV 和 XLSX 文件
    files = [f for f in os.listdir(input_dir) 
             if f.lower().endswith(('.csv', '.xlsx'))]
    
    if not files:
        print(f"在 {input_dir} 中未找到CSV或XLSX文件")
        return
    
    success_count = 0
    for file in files:
        input_path = os.path.join(input_dir, file)
        if transpose_file(input_path, output_dir):
            success_count += 1
    
    print(f"\n处理完成！成功转置 {success_count} / {len(files)} 个文件。")
    print(f"输出目录: {output_dir}")

if __name__ == "__main__":
    main()