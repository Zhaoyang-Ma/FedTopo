#!/usr/bin/env bash
# Prepare the FedTopo runtime environment (install conda and a matching CUDA first).
set -e

# Create the conda environment from env_cuda_latest.yaml
conda env create -f env_cuda_latest.yaml

echo "Environment created. Run: conda activate fedtopo"
echo "Then: cd system && bash run_fedtopo.sh"
