import sys

# 输入文件路径
input_fasta = sys.argv[1]
result_tsv = sys.argv[2]
sorted_output = sys.argv[3]

# 读取原始序列 ID 顺序
sequence_order = []
with open(input_fasta, "r") as fasta_file:
    for line in fasta_file:
        if line.startswith(">"):
            sequence_order.append(line[1:].strip())  # 去掉 ">"

# 读取 TSV 文件
result_data = {}
with open(result_tsv, "r") as tsv_file:
    for line in tsv_file:
        parts = line.strip().split("\t")
        result_data[parts[0]] = line.strip()  # 以序列 ID 为键存储行内容

# 重新排序并写入输出
with open(sorted_output, "w") as output_file:
    for seq_id in sequence_order:
        if seq_id in result_data:
            output_file.write(result_data[seq_id] + "\n")
        else:
            # 如果某个序列未分类，写入未分类行
            output_file.write(f"{seq_id}\tUnclassified\n")

print(f"排序完成，结果已保存至 {sorted_output}")
