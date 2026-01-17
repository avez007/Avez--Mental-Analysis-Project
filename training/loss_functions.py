import torch.nn as nn
import torch

def get_loss_function(weight=None, label_smoothing=0.0):
    """
    Returns CrossEntropyLoss.
    args:
        weight: Class weights (tensor)
        label_smoothing: Float (e.g. 0.1)
    """
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
