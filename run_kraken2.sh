#!/bin/bash
set -e

# 参数设置
THREADS=20
DB_PATH="./MicroRAG_Kraken_db"              # 相对路径：Kraken2 数据库
INPUT_FILE="./input.fasta"                  # 相对路径：输入 fasta 文件
OUTPUT_DIR="./kraken_out"                   # 相对路径：输出目录

# 创建输出文件夹
mkdir -p "$OUTPUT_DIR"

# 取输入文件名（去掉路径和扩展名）
base_name=$(basename "$INPUT_FILE" .fasta)
output_file="$OUTPUT_DIR/${base_name}.csv"

echo "🧩 Running Kraken2 on ${INPUT_FILE} ..."
kraken2 --db "$DB_PATH" \
        --threads "$THREADS" \
        --output "$output_file" \
        "$INPUT_FILE"

echo "✅ Kraken2 classification finished. Result saved to: $output_file"
