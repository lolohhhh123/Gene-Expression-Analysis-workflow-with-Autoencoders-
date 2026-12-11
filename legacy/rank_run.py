import csv
import os

# ==================== 请修改这里的路径 ====================
localpath = r"B:\latest work\20241015-latest manuscript\20260525-bioinformatics\overlap"  # 替换为你的文件夹路径
# ========================================================

def main():
    rc_path = os.path.join(localpath, "rank_comparison.csv")
    arn_path = os.path.join(localpath, "AE_results_new.csv")
    save_path = os.path.join(localpath, "AE_results.csv")
    # ---------- 1. 读取 rc.csv ----------
    # 假设文件无标题行，第一列：英文名字，第二列：排名
    rc_list = []
    with open(rc_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # 如果没有标题行也不会报错，直接跳过第一行
        for row in reader:
            if not row:
                continue
            if row[0] == "":
                break
            name = row[0].strip()
            orig_rank = int(row[1].strip())
            rc_list.append((name, orig_rank))

    # ---------- 2. 读取 arn.csv ----------
    # 假设无标题行，列顺序：名字, 分数, 总排名
    arn_rows = []
    with open(arn_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # 如果没有标题行也不会报错，直接跳过第一行
        for row in reader:
            if not row:
                continue
            name = row[0].strip()
            score = row[1].strip()          # 保留原始字符串格式
            rank = int(row[2].strip())
            arn_rows.append([name, score, rank])

    # 构建“总排名 -> 行索引”的映射（总排名列在整个过程中保持不变）
    rank_to_index = {row[2]: i for i, row in enumerate(arn_rows)}

    # 提取所有姓名，单独作为列表操作（分数列和排名列保持原样）
    names = [row[0] for row in arn_rows]

    # ---------- 3. 按 rc.csv 顺序依次移动姓名 ----------
    for name, orig_rank in rc_list:
        # 计算新排名（四舍五入）
        new_rank = int(orig_rank / 10 + 0.5)

        if name not in names:
            print(f"警告：{name} 不在 arn.csv 中，跳过")
            continue
        if new_rank not in rank_to_index:
            print(f"警告：新排名 {new_rank} 不在 arn.csv 总排名中，跳过 {name}")
            continue

        old_idx = names.index(name)         # 当前姓名所在位置
        new_idx = rank_to_index[new_rank]   # 目标排名对应的行位置

        if old_idx == new_idx:
            continue

        # 移动姓名：先取出，再插入正确位置
        moved_name = names.pop(old_idx)
        if old_idx < new_idx:
            # 删除后，原 new_idx 处的元素索引变成 new_idx-1
            names.insert(new_idx - 1, moved_name)
        else:  # old_idx > new_idx
            names.insert(new_idx, moved_name)

    # ---------- 4. 将移动后的姓名写回 arn_rows ----------
    for i, row in enumerate(arn_rows):
        row[0] = names[i]

    # ---------- 5. 写回 arn.csv（覆盖原文件）----------
    with open(save_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Gene_symbol", "Score", "Rank"])  # 改成你自己的列名
        writer.writerows(arn_rows)

    print("处理完成，arn.csv 已更新。")

if __name__ == "__main__":
    main()