import numpy as np
import torch

class EarlyStopping:
    """Early stops the training if validation metric (e.g. F1) doesn't improve after a given patience."""
    def __init__(self, patience=5, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_score_max = -np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.should_stop = False # For compatibility

    def step(self, score, model=None):
        """
        score: metric to maximize (e.g. F1)
        """
        if self.best_score is None:
            self.best_score = score
            # self.save_checkpoint(score, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                self.should_stop = True
        else:
            self.best_score = score
            # self.save_checkpoint(score, model)
            self.counter = 0
