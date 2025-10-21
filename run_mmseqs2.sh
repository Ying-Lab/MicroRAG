#!/bin/bash
set -e

# 参数设置
INPUT_FILE="./input.fasta"                      # 相对路径：输入 fasta 文件
DB_PATH="./MicroRAG_mmseq_DB"                   # 相对路径：MMseqs2 数据库
OUTPUT_DIR="./mmseqs_out"                       # 相对路径：输出目录
RESULT_DIR="./mmseqs_out/result"                # 相对路径：最终结果目录
TMP_DIR="./mmseqs_tmp"                          # 相对路径：临时目录

# 创建必要文件夹
mkdir -p "$OUTPUT_DIR" "$RESULT_DIR" "$TMP_DIR"

# 获取文件名
filename=$(basename "$INPUT_FILE" .fasta)

echo "🧬 Running MMseqs2 easy-taxonomy on ${INPUT_FILE} ..."
mmseqs easy-taxonomy "$INPUT_FILE" "$DB_PATH" "$OUTPUT_DIR/$filename" "$TMP_DIR" --search-type 3
echo "Processed $INPUT_FILE"

# 查找输出的 tsv 文件
tsv_file="$OUTPUT_DIR/${filename}_lca.tsv"

if [[ -f "$tsv_file" ]]; then
    echo "📄 Found TSV file: $tsv_file"
    python3 rerange_tsv.py "$INPUT_FILE" "$tsv_file" "$RESULT_DIR/${filename}_sorted.csv"
    echo "✅ MMseqs2 result saved to: $RESULT_DIR/${filename}_sorted.csv"
else
    echo "⚠️ TSV not found for $INPUT_FILE"
fi

echo "🎯 MMseqs2 taxonomy finished."
