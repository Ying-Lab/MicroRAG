#!/bin/bash
set -e

echo "=== Building MicroRAG Databases ==="

# ========== Paths ==========
DATA_DIR="/workspace/data/tools/data/all_train_genome"
TAXONOMY_DIR="/workspace/data/tools/mmseq/taxonomy"
SEQ2TAX="/workspace/data/tools/mmseq/seqid2taxid.map"

MMSEQ_DB="MicroRAG_mmseq_DB"
KRAKEN_DB="/workspace/data/tools/data/test_git/MicroRAG_Kraken_db"

# ========== Build MMseqs2 DB ==========
mmseqs createdb "${DATA_DIR}/all_train1020.fasta" "${MMSEQ_DB}"
mmseqs createtaxdb "${MMSEQ_DB}" tmp/ --ncbi-tax-dump "${TAXONOMY_DIR}" --tax-mapping-file "${SEQ2TAX}"

echo "✅ MMseqs2 DB built successfully."

# ========== Build Kraken2 DB ==========
kraken2-build --add-to-library "${DATA_DIR}/all_train1020.fasta" --db "${KRAKEN_DB}"
kraken2-build --build --db "${KRAKEN_DB}"

echo "✅ Kraken2 DB built successfully."
