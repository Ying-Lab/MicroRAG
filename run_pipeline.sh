#!/bin/bash
set -e

# ======================
# 用户输入
# ======================
FASTA_FILE="$1"
if [ -z "$FASTA_FILE" ]; then
    echo "❌ Usage: bash run_pipeline.sh <input_fasta>"
    exit 1
fi

# ======================
# 参数配置（相对路径）
# ======================
THREADS=20

# 数据库路径
KRAKEN_DB="./MicroRAG_Kraken_db"
MMSEQS_DB="./MicroRAG_mmseq_DB"

# 输出目录
KRAKEN_OUT="./kraken_out"
MMSEQS_OUT="./mmseqs_out"
MMSEQS_TMP="./mmseqs_tmp"
MMSEQS_RESULT="./mmseqs_out/result"

# rerange 脚本路径（用于转换 MMseqs 输出）
RERANGE_SCRIPT="./rerange_tsv.py"

# ======================
# 创建输出目录
# ======================
mkdir -p "$KRAKEN_OUT" "$MMSEQS_OUT" "$MMSEQS_TMP" "$MMSEQS_RESULT"

# 获取输入文件名（不含扩展名）
BASE_NAME=$(basename "$FASTA_FILE" .fasta)

# ======================
# Step 1. Kraken2 分类
# ======================
echo "🧬 Step 1: Running Kraken2..."
kraken2 \
  --db "$KRAKEN_DB" \
  --threads "$THREADS" \
  --output "$KRAKEN_OUT/${BASE_NAME}.csv" \
  "$FASTA_FILE"

echo "✅ Kraken2 finished: $KRAKEN_OUT/${BASE_NAME}.csv"

# ======================
# Step 2. MMseqs2 分类
# ======================
echo "🧫 Step 2: Running MMseqs2..."
mmseqs easy-taxonomy "$FASTA_FILE" "$MMSEQS_DB" "$MMSEQS_OUT/$BASE_NAME" "$MMSEQS_TMP" --search-type 3

TSV_FILE="$MMSEQS_OUT/${BASE_NAME}_lca.tsv"
if [[ -f "$TSV_FILE" ]]; then
    echo "📄 Processing MMseqs2 TSV: $TSV_FILE"
    python3 "$RERANGE_SCRIPT" "$FASTA_FILE" "$TSV_FILE" "$MMSEQS_RESULT/${BASE_NAME}_sorted.csv"
    echo "✅ MMseqs2 finished: $MMSEQS_RESULT/${BASE_NAME}_sorted.csv"
else
    echo "⚠️ MMseqs2 TSV not found: $TSV_FILE"
    exit 1
fi

# ======================
# Step 3. 更新 config.py 路径
# ======================
echo "⚙️ Updating config.py paths..."

# 使用 sed 动态替换 config.py 中的路径
sed -i "s|^fasta_path *=.*|fasta_path = \"$FASTA_FILE\"|g" config.py
sed -i "s|^kraken_path *=.*|kraken_path = \"$KRAKEN_OUT/${BASE_NAME}.csv\"|g" config.py
sed -i "s|^mmseqs_path *=.*|mmseqs_path = \"$MMSEQS_RESULT/${BASE_NAME}_sorted.csv\"|g" config.py

echo "✅ config.py updated successfully."

# ======================
# Step 4. Deepurify 推理
# ======================
echo "🤖 Step 3: Running Deepurify model prediction..."
python3 main.py

echo "🎯 All done! Final result saved to $(grep -Po '(?<=output_csv = ).*' config.py | tr -d '\"')"
