import os
from collections import defaultdict

import numpy as np
import torch

# Dataset root: dataset/ under the repo root (this file lives in system/utils/, two levels up).
DATASET_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'dataset')


def read_data(dataset, idx, is_train=True):
    split = 'train' if is_train else 'test'
    file = os.path.join(DATASET_ROOT, dataset, split, f'{idx}.npz')
    with open(file, 'rb') as f:
        data = np.load(f, allow_pickle=True)['data'].tolist()
    return data


def read_client_data(dataset, idx, is_train=True, few_shot=0):
    data = read_data(dataset, idx, is_train)
    data_list = process_image(data)

    if is_train and few_shot > 0:
        shot_cnt_dict = defaultdict(int)
        data_list_new = []
        for data_item in data_list:
            label = data_item[1].item()
            if shot_cnt_dict[label] < few_shot:
                data_list_new.append(data_item)
                shot_cnt_dict[label] += 1
        data_list = data_list_new
    return data_list


def process_image(data):
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]
