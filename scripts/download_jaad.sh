#!/bin/bash
# Download JAAD annotations

echo "Downloading JAAD annotations..."
git clone https://github.com/ykotseruba/JAAD.git data/JAAD/repo || true
cp -r data/JAAD/repo/annotations data/JAAD/annotations || true
cp data/JAAD/repo/jaad_data.py src/data/jaad_data_official.py 2>/dev/null || true
echo "JAAD annotations downloaded (if repo available). Video clips from:"
echo "https://data.nvision2.eecs.yorku.ca/JAAD_dataset/"
echo "Place clips in data/JAAD/JAAD_clips/" 
