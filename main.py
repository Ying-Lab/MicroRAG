import os
import csv
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from Bio import SeqIO
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from EncoderModels import Gseqformer
from tokenizer import CharacterTokenizer
import config

import warnings
warnings.filterwarnings("ignore")


# ======================
# Utility Functions
# ======================
def load_kmer_vocab(vocab_path):
    vocab = {}
    with open(vocab_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                mer, idx = parts
                vocab[mer.upper()] = int(idx)
    return vocab


def kmer_indices(seq, vocab, k, unk_idx=1, add_sos_eos=True):
    seq = seq.upper()
    idxs = []
    if len(seq) >= k:
        for i in range(len(seq) - k + 1):
            mer = seq[i:i + k]
            idxs.append(vocab.get(mer, unk_idx))
    if add_sos_eos:
        idxs = [0] + idxs + [1]
    return idxs


def load_taxid_to_token_mapping(csv_path):
    df = pd.read_csv(csv_path, delimiter=',', header=None, usecols=[0, 1, 2],
                     names=["taxid", "category", "label"])
    cat2tok = {
        "bacteria": 3,
        "Fungi": 5,
        "Virus": 2,
        "Archera": 4,
        "Plasmid": 1,
        "No": 0
    }
    return {row["taxid"]: cat2tok.get(row["category"], 0) for _, row in df.iterrows()}


def load_kraken_results(kraken_txt_path, taxid_to_token):
    out = []
    with open(kraken_txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                try:
                    taxid = int(parts[2])
                    out.append(taxid_to_token.get(taxid, 0))
                except ValueError:
                    out.append(0)
            else:
                out.append(0)
    return out


def load_mmseqs_results(mmseq_csv_path, taxid_to_token):
    out = []
    with open(mmseq_csv_path, 'r') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            try:
                taxid = int(row[1])
                out.append(taxid_to_token.get(taxid, 0))
            except (ValueError, IndexError):
                out.append(0)
    return out


def read_fasta(fasta_file):
    seqs, ids = [], []
    for rec in SeqIO.parse(fasta_file, "fasta"):
        seqs.append(str(rec.seq))
        ids.append(rec.id)
    return seqs, ids


def split_into_fragments(seq, frag_len=500):
    return [seq[i:i + frag_len] for i in range(0, len(seq), frag_len)] if seq else [""]


# ======================
# Dataset
# ======================
class FragmentDataset(Dataset):
    def __init__(self, fasta_path, kraken_path, mmseqs_path, taxid_csv,
                 vocab3_path, vocab4_path, tokenizer, frag_len=500):
        self.tokenizer = tokenizer
        self.frag_len = frag_len

        self.vocab3 = load_kmer_vocab(vocab3_path)
        self.vocab4 = load_kmer_vocab(vocab4_path)

        self.tax2tok = load_taxid_to_token_mapping(taxid_csv)
        kraken = load_kraken_results(kraken_path, self.tax2tok)
        mmseqs = load_mmseqs_results(mmseqs_path, self.tax2tok)

        self.seqs, self.ids = read_fasta(fasta_path)
        assert len(self.seqs) == len(kraken) == len(mmseqs), \
            "Mismatch between FASTA / Kraken / MMseqs record counts. Please check ordering consistency."

        self.items = []
        for i, seq in enumerate(tqdm(self.seqs, desc="Preparing fragments")):
            fragments = split_into_fragments(seq, frag_len=self.frag_len)
            rag_pair = torch.tensor([kraken[i], mmseqs[i]], dtype=torch.long)
            for j, frag in enumerate(fragments):
                char_ids = self.tokenizer(frag, return_tensors='pt')['input_ids'].squeeze(0)
                k3 = kmer_indices(frag, self.vocab3, k=3, unk_idx=1, add_sos_eos=True)
                k4 = kmer_indices(frag, self.vocab4, k=4, unk_idx=1, add_sos_eos=True)
                self.items.append((i, j, char_ids, k3, k4, rag_pair))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        seq_idx, frag_idx, char_ids, k3, k4, rag_pair = self.items[idx]
        return seq_idx, frag_idx, char_ids, torch.tensor(k3, dtype=torch.long), torch.tensor(k4, dtype=torch.long), rag_pair


# ======================
# Collate function
# ======================
def pad_to_len(tensor, length, pad_value=0):
    if tensor.size(0) > length:
        return tensor[:length]
    elif tensor.size(0) < length:
        pad = torch.full((length - tensor.size(0),), pad_value, dtype=tensor.dtype)
        return torch.cat([tensor, pad], dim=0)
    return tensor


def collate_fn(batch, fixed_len=config.fixed_length):
    seq_idx, frag_idx, chars, k3, k4, rag = zip(*batch)

    chars_pad = torch.stack([pad_to_len(t, fixed_len, 0) for t in chars], dim=0)
    k3_pad = torch.stack([pad_to_len(t, fixed_len, 0) for t in k3], dim=0)
    k4_pad = torch.stack([pad_to_len(t, fixed_len, 0) for t in k4], dim=0)
    rag = torch.stack(rag, dim=0)

    return (
        chars_pad,
        k3_pad,
        k4_pad,
        rag,
        torch.tensor(seq_idx, dtype=torch.long),
        torch.tensor(frag_idx, dtype=torch.long),
    )


# ======================
# Main logic
# ======================
def main():
    tokenizer = CharacterTokenizer(**config.tokenizer_params)

    dataset = FragmentDataset(
        fasta_path=config.fasta_path,
        kraken_path=config.kraken_path,
        mmseqs_path=config.mmseqs_path,
        taxid_csv=config.taxid_csv,
        vocab3_path=config.vocab_3mer_path,
        vocab4_path=config.vocab_4mer_path,
        tokenizer=tokenizer,
        frag_len=config.fragment_length,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True
    )

    model = Gseqformer(in_channels=384).to(config.device)
    state = torch.load(config.model_path, map_location=config.device)
    model.load_state_dict(state)
    model.eval()

    num_seqs = len(dataset.seqs)
    sum_logits = [torch.zeros(4, device=config.device) for _ in range(num_seqs)]
    cnt_logits = [0 for _ in range(num_seqs)]

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            chars, k3, k4, rag, seq_idx, frag_idx = batch
            chars = chars.to(config.device)
            k3 = k3.to(config.device)
            k4 = k4.to(config.device)
            rag = rag.to(config.device)

            outputs = model(chars, rag, k3, k4)

            for i in range(outputs.size(0)):
                si = int(seq_idx[i].item())
                sum_logits[si] = sum_logits[si] + outputs[i]
                cnt_logits[si] += 1

    results = []
    for si in range(num_seqs):
        if cnt_logits[si] == 0:
            probs = torch.full((4,), 1.0 / 4)
        else:
            avg_logits = sum_logits[si] / cnt_logits[si]
            probs = F.softmax(avg_logits, dim=0).detach().cpu()

        row = {"Seq_ID": dataset.ids[si]}
        for c, cname in enumerate(config.class_names):
            row[cname] = float(probs[c])
        results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(config.output_csv, index=False)
    print(f"\n✅ Sequence-level prediction probabilities saved to {config.output_csv}")


if __name__ == "__main__":
    main()
