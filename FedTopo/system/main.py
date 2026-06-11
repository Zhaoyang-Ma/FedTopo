#!/usr/bin/env python
import argparse
import os
import time
import warnings

import numpy as np
import torch

from flcore.servers.servertopo import FedTopo
from utils.result_utils import average_data

warnings.simplefilter("ignore")
torch.manual_seed(0)


# Heterogeneous backbone pool. The key is the model_family name; the value is the list of
# per-client backbone constructor expressions (assigned to clients round-robin by index).
# The paper's main experiments use HtFE-img-8 (8 heterogeneous backbones:
# CNN + GoogLeNet + MobileNetV2 + ResNet-18/34/50/101/152).
def build_models(args):
    if args.model_family == "HtFE-img-2":
        # Mild: CNN + ResNet-18
        return [
            'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)',  # 32x32 images
            'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)',
        ]
    elif args.model_family == "HtFE-img-4":
        # Moderate: CNN + GoogLeNet + MobileNetV2 + ResNet-18
        return [
            'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)',
            'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)',
            'mobilenet_v2(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)',
        ]
    elif args.model_family == "HtFE-img-8":
        # Strong (paper main experiments): 8 heterogeneous backbones. The CNN `dim` depends
        # on the input size: 1600 for 32x32, 10816 for 64x64 (Tiny-ImageNet).
        cnn_dim = 10816 if args.dataset == "TinyImagenet" else 1600
        return [
            f'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim={cnn_dim})',
            'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)',
            'mobilenet_v2(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)',
            'torchvision.models.resnet152(pretrained=False, num_classes=args.num_classes)',
        ]
    else:
        raise NotImplementedError(f"Unknown model_family: {args.model_family}")


def run(args):
    time_list = []

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        args.models = build_models(args)
        for model in args.models:
            print(model)

        if args.algorithm == "FedTopo":
            server = FedTopo(args, i)
        else:
            raise NotImplementedError(f"Unknown algorithm: {args.algorithm}")

        server.train()

        time_list.append(time.time() - start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")

    # Aggregate results across runs.
    average_data(dataset=args.dataset, algorithm=args.algorithm, goal=args.goal, times=args.times)

    print("All done!")


if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    # General settings
    parser.add_argument('-go', "--goal", type=str, default="test",
                        help="Identifier for this experiment")
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="Cifar10")
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model_family", type=str, default="HtFE-img-8",
                        choices=["HtFE-img-2", "HtFE-img-4", "HtFE-img-8"],
                        help="Heterogeneous backbone pool (HtFE-img-8 for the main experiments)")
    parser.add_argument('-lbs', "--batch_size", type=int, default=256)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.05,
                        help="Local learning rate")
    parser.add_argument('-gr', "--global_rounds", type=int, default=500,
                        help="Number of communication rounds (500 in the paper)")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1,
                        help="Local epochs per round")
    parser.add_argument('-algo', "--algorithm", type=str, default="FedTopo")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Fraction of clients participating per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Whether the participation ratio is random each round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Number of previously finished runs (for resuming)")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Number of independent repeated runs")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Evaluate every this many rounds")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='temp',
                        help="Checkpoint directory; 'temp' is auto-cleaned at the end of the run")
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-fd', "--feature_dim", type=int, default=512,
                        help="Unified feature dimension d (default 512)")
    parser.add_argument('-mfn', "--models_folder_name", type=str, default='',
                        help="Directory of pre-trained models")
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100,
                        help="Tolerance rounds for auto_break")
    # Slow-client simulation
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0)
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0)
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0)
    parser.add_argument('-ts', "--time_select", type=bool, default=False)
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000)

    # ===== FedTopo hyperparameters =====
    # Topology-aware auxiliary loss weight lambda (paper Eq.(13), default 1.0)
    parser.add_argument('-lam', "--lamda", type=float, default=1.0)
    # Logit modulation strength gamma (paper Eq.(12), default 1.0)
    parser.add_argument('-ts_scale', "--topo_scale", type=float, default=1.0)
    # Number of Top-q negatives q (paper Eq.(11), default 3)
    parser.add_argument('-tk', "--topo_topk", type=int, default=3)
    # Topology-guidance warm-up rounds (paper default 3)
    parser.add_argument('-wu', "--topo_warmup_rounds", type=int, default=3)
    # Global topology EMA coefficient rho (paper Eq.(8), default 0.7)
    parser.add_argument('-ema', "--relation_ema_beta", type=float, default=0.7)
    parser.add_argument('--use_relation_ema', type=lambda s: s.lower() != 'false', default=True,
                        help="Whether to EMA-smooth Rg (paper Eq.(8))")
    # Reliability-weight form: harmonic (paper Eq.(5)) or min (legacy)
    parser.add_argument('-rw', "--reliability_weight", type=str, default="harmonic",
                        choices=["harmonic", "min"])
    # Minimum per-pair sample-count threshold (not in the paper; 0 disables it)
    parser.add_argument('-mpc', "--min_pair_count", type=int, default=0)
    # Whether local guidance uses the reliability matrix Sg (paper Eq.(9), default on)
    parser.add_argument('--use_reliability', type=lambda s: s.lower() != 'false', default=True,
                        help="Whether local topology guidance weights by Sg (paper Eq.(9))")
    parser.add_argument('--reliability_eps', type=float, default=1e-12)

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not available, fallback to cpu.\n")
        args.device = "cpu"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=', getattr(args, arg))
    print("=" * 50)

    run(args)
