import torch
from pathlib import Path

# ======================
# Device configuration
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# Base paths (相对路径)
# ======================
BASE_DIR = Path(__file__).resolve().parent  # 当前脚本所在目录

# ======================
# Input paths
# ======================
fasta_path   = BASE_DIR / "data/Real_world_data/FMT/co_assemble/final_contigs/rename/after_cdhit_renamed.fasta"
kraken_path  = BASE_DIR / "tools/Real_world_data/kraken/after_cdhit_renamed.csv"
mmseqs_path  = BASE_DIR / "tools/Real_world_data/mmseq/FMT1/after_cdhit_renamed_sorted.csv"
taxid_csv    = BASE_DIR / "Deepurify/data_process/kraken_out/Class2taxid.csv"
model_path   = BASE_DIR / "Deepurify/Model/model_path/best_model.pt"

# ======================
# Vocabulary paths
# ======================
vocab_3mer_path = BASE_DIR / "Deepurify-DB/Vocabs/3Mer_vocabulary.txt"
vocab_4mer_path = BASE_DIR / "Deepurify-DB/Vocabs/4Mer_vocabulary.txt"

# ======================
# Output
# ======================
output_csv = BASE_DIR / "prediction_probabilities.csv"
class_names = ["Plasmid", "Virus", "Prokaryote", "Eukaryote"]

# ======================
# Tokenizer parameters
# ======================
tokenizer_params = {
    "characters": ['A', 'C', 'G', 'T', 'N'],
    "model_max_length": 50000 + 2,
    "add_special_tokens": False,
    "padding_side": "left"
}

# ======================
# Fragment and model parameters
# ======================
fragment_length = 500
batch_size = 64
fixed_length = 502
