# FedTopo: Relation-Level Topology Sharing for Model-Heterogeneous Federated Learning

FedTopo is a global knowledge-sharing framework for **model-heterogeneous federated learning**. Unlike methods that share model parameters, distilled predictions, or class-prototype coordinates, FedTopo shares **relation-level class topology** — capturing *how classes relate within each client* rather than *where each class lies* in feature space. Even when heterogeneous backbones make absolute representations non-aligned, semantically related classes tend to preserve similar neighborhood structure, so relation topology is a more transferable knowledge carrier.


## Method Overview

Each communication round of FedTopo has three stages (see Section IV of the paper):

1. **Relation-level topology construction (client).** Compute per-class prototypes `p_c` from local features (Eq.(2)), then build the local relation matrix from pairwise prototype cosine similarity:
   `R_k(c, c') = (1 + cos(p_c, p_c')) / 2 ∈ [0, 1]` (Eq.(3)). Only `(R_k, n_k)` is uploaded, where `n_k` are the per-class sample counts; **prototypes never leave the client**.

2. **Reliability-aware global topology aggregation (server).**
   - Missing mask `M_k(c,c') = 1[n_c>0]·1[n_c'>0]` (Eq.(4));
   - Reliability weight `w_k(c,c') = M_k · n_c·n_c' / (n_c + n_c' + ε)` (Eq.(5), proportional to the harmonic mean of the two class counts);
   - Weighted aggregation yields the global relation `R_g` (Eq.(6)) and the reliability matrix `S_g` (Eq.(7), normalized to `[0,1]` by the most strongly supported pair);
   - EMA smoothing of `R_g`: `R_g^t = ρ R_g^{t-1} + (1-ρ) R̃_g^t` (Eq.(8)).

3. **Topology-guided local training (client).** For the ground-truth class `y`, form `A_y = R_g(y,:) ⊙ S_g(y,:)` (Eq.(9)), select the Top-q locally-present negatives that are both similar and reliable (Eq.(10)-(11)), and raise their logits to create stronger competition: `o'_k = o_k + γ·B_y` (Eq.(12)). The total loss is `L_k = ℓ(o_k, y) + λ·ℓ(o'_k, y)` (Eq.(13)). The global topology is **used only during training, with no inference overhead**.

## Repository Structure

```
system/
├── main.py                       # Entry point: arg parsing + backbone pool + training launch
├── run_fedtopo.sh                # Reproduction script with the paper's default config
├── flcore/
│   ├── clients/
│   │   ├── clientbase.py         # Client base class (data loading, evaluation, model I/O)
│   │   └── clienttopo.py         # FedTopo client: topology construction + guided training
│   ├── servers/
│   │   ├── serverbase.py         # Server base class (client selection, evaluation, saving)
│   │   └── servertopo.py         # FedTopo server: reliability-aware topology aggregation
│   └── trainmodel/
│       ├── models.py             # BaseHeadSplit / FedAvgCNN
│       └── mobilenet_v2.py       # Custom MobileNetV2 backbone
└── utils/                        # Data reading and result-aggregation utilities
```

## Environment

Install a CUDA toolkit matching your GPU and conda, then:

```bash
conda env create -f env_cuda_latest.yaml   # adjust the torch version via pip if needed
conda activate fedtopo
```

## Data Preparation

Experiments use CIFAR-10 / CIFAR-100 / Tiny-ImageNet, partitioned non-IID into
`dataset/<Dataset>/{train,test}/<client_id>.npz`.

- **Dirichlet** label skew: default `α_Dir = 0.1`;
- **Pathological** label skew: each client holds 2 / 10 / 20 classes on CIFAR-10/100 and Tiny-ImageNet respectively.

## Running

```bash
cd system
bash run_fedtopo.sh          # runs CIFAR-10 by default (CIFAR-100 / Tiny-ImageNet commented inside)
```

Or call directly:

```bash
python main.py -data Cifar10 -ncl 10 -m HtFE-img-8 -algo FedTopo \
    -gr 500 -nc 20 -jr 1.0 -ls 1 -lbs 256 -lr 0.05 -fd 512 \
    -lam 1.0 -ts_scale 1.0 -tk 3 -wu 3 -ema 0.7
```

If a run crashes, you can manually clean the `temp/` checkpoints with `python clean_temp_files.py`.

## Key Hyperparameters

| Param   | CLI         | Default | Meaning (paper)                              |
| ------- | ----------- | ------- | -------------------------------------------- |
| λ       | `-lam`      | 1.0     | Topology auxiliary loss weight (Eq.(13))     |
| γ       | `-ts_scale` | 1.0     | Logit modulation strength (Eq.(12))          |
| q       | `-tk`       | 3       | Number of Top-q negatives (Eq.(11))          |
| ρ       | `-ema`      | 0.7     | Global topology EMA coefficient (Eq.(8))     |
| warm-up | `-wu`       | 3       | Pure local training for the first few rounds |
| d       | `-fd`       | 512     | Unified feature dimension                    |

**Implementation-consistency switches** (defaults match the paper; useful for ablations / reproducing historical results):

- `--reliability_weight {harmonic,min}`: reliability-weight form, default `harmonic` (paper Eq.(5)); `min` is the earlier implementation.
- `--use_reliability {True,False}`: whether local guidance uses the reliability matrix `S_g` (paper Eq.(9)), default `True`.
- `--min_pair_count`: minimum per-pair sample-count threshold, default `0` (off; not part of the paper).
- `--use_relation_ema {True,False}`: whether to EMA-smooth `R_g`, default `True`.

## Model Heterogeneity Settings

`-m HtFE-img-8` is the paper's main 8-backbone heterogeneous pool (assigned round-robin by client index):
CNN, GoogLeNet, MobileNetV2, ResNet-18/34/50/101/152. Each backbone ends with an adaptive
average-pooling layer producing a unified `d=512` feature. `HtFE-img-2` (CNN + ResNet-18) and
`HtFE-img-4` (+ GoogLeNet + MobileNetV2) are also provided for the model-heterogeneity ablation.

## Citation

If this repository helps your research, please cite the FedTopo paper. The formal paper is under review.

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
