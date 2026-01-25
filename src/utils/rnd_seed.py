import numpy as np
import random as rnd
import torch


def set_seed():
    torch.backends.cudnn.deterministic = True
    rnd.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    np.random.seed(1)
