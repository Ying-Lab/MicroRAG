# 🧬 MicroRAG: A Hybrid Language Model Retrieval-Augmented by Reference-Based Algorithms for Metagenomic Contig Classification

**MicroRAG** is a hybrid framework that combines **language models** with **reference-based tools (Kraken2 / MMseqs2)** to achieve high-accuracy classification of metagenomic contigs.  
This method is proposed in the paper:

> **MicroRAG: A Hybrid Language Model Retrieval-Augmented by Reference-Based Algorithms for Metagenomic Contig Classification**

---

## 📘 Project Overview

MicroRAG classifies metagenomic contigs into four categories:
- 🧫 **Prokaryote**  
- 🦠 **Virus**  
- 🧬 **Plasmid**  
- 🍄 **Eukaryote**

The framework combines:  
1. **Reference-based algorithms** (Kraken2, MMseqs2) for database-supported predictions;  
2. **Language model encoders** for sequence pattern learning;  
3. **RAG (Retrieval-Augmented Generation)** strategy to integrate both features,  
achieving robust classification for short or unknown sequences.

---


## File Structure
```
.
|-- Convolutions.py
|-- EncoderModels.py
|-- FormerLayers.py
|-- VIRAG_test_Final_real_world.py
|-- Vocabs
|   |-- 3Mer_vocabulary.txt
|   |-- 4Mer_vocabulary.txt
|   |-- Class2taxid.csv
|   `-- taxa_vocabulary.txt
|-- build_databases.sh
|-- config.py
|-- install_tools.sh
|-- main.py
|-- model_path
|   `-- best_model.pt
|-- rerange_tsv.py
|-- run_kraken2.sh
|-- run_mmseqs2.sh
|-- run_pipeline.sh
`-- tokenizer.py

```

## ⚙️ Environment Setup

### 1️⃣ Create Conda Environment

```bash
conda create -n microrag python=3.10 -y
conda activate microrag
