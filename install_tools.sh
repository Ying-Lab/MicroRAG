#!/bin/bash
set -e

echo "=== Installing Kraken2 and MMseqs2 ==="

# ---------- Install Kraken2 ----------
echo "[1/2] Installing Kraken2..."
if [ ! -d "kraken2" ]; then
    git clone https://github.com/DerrickWood/kraken2.git
fi
cd kraken2
bash install_kraken2.sh /usr/local/bin
cd ..

# ---------- Install MMseqs2 ----------
echo "[2/2] Installing MMseqs2..."
if [ ! -f "mmseqs-linux-avx2.tar.gz" ]; then
    wget https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz
fi
tar -xzf mmseqs-linux-avx2.tar.gz
mv mmseqs/bin/mmseqs /usr/local/bin/
chmod +x /usr/local/bin/mmseqs

echo "✅ Installation completed! Test with:"
echo "   kraken2 --version"
echo "   mmseqs"
