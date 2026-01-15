import torch
import numpy as np
import random

def set_seed(seed=7):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def euclidean_distance(x, y):
    return np.sqrt(np.sum((x - y) ** 2))
