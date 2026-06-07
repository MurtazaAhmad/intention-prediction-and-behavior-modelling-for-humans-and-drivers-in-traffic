#!/bin/bash
# Download PIE annotations (small) — video clips are optional (~74GB)
echo "Downloading PIE annotations..."
git clone https://github.com/aras62/PIE.git data/PIE_dataset/repo || true
cp -r data/PIE_dataset/repo/annotations data/PIE_dataset/annotations || true
cp data/PIE_dataset/repo/utilities/pie_data.py src/data/pie_data_official.py 2>/dev/null || true
echo "PIE annotations downloaded (if repo available). Video clips must be downloaded separately from:"
echo "https://data.nvision2.eecs.yorku.ca/PIE_dataset/"
echo "Place clips in data/PIE_dataset/PIE_clips/" 
