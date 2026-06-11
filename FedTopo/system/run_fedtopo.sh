#!/usr/bin/env bash
# FedTopo reproduction script: the paper's main-experiment default configuration.
#   N=20 clients, full participation, 500 rounds, 1 local epoch, batch 256,
#   SGD lr=0.05, d=512.
#   Hyperparameters: lambda=1.0, gamma=1.0, q=3, rho=0.7, 3 warm-up rounds.
# Data must be pre-partitioned into dataset/<Dataset>/ (see PFLlib's data-generation scripts).
set -e

# ---------- CIFAR-10 (Dirichlet alpha=0.1, 8 heterogeneous backbones) ----------
python main.py \
    -data Cifar10 -ncl 10 \
    -m HtFE-img-8 -algo FedTopo \
    -gr 500 -nc 20 -jr 1.0 -ls 1 -lbs 256 -lr 0.05 -fd 512 \
    -lam 1.0 -ts_scale 1.0 -tk 3 -wu 3 -ema 0.7 \
    -go fedtopo_cifar10

# ---------- CIFAR-100 ----------
# python main.py -data Cifar100 -ncl 100 -m HtFE-img-8 -algo FedTopo \
#     -gr 500 -nc 20 -jr 1.0 -ls 1 -lbs 256 -lr 0.05 -fd 512 \
#     -lam 1.0 -ts_scale 1.0 -tk 3 -wu 3 -ema 0.7 -go fedtopo_cifar100

# ---------- Tiny-ImageNet ----------
# python main.py -data TinyImagenet -ncl 200 -m HtFE-img-8 -algo FedTopo \
#     -gr 500 -nc 20 -jr 1.0 -ls 1 -lbs 256 -lr 0.05 -fd 512 \
#     -lam 1.0 -ts_scale 1.0 -tk 3 -wu 3 -ema 0.7 -go fedtopo_tinyimagenet
