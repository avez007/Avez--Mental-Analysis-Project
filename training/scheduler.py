import torch.optim as optim

def get_scheduler(optimizer, mode='max', patience=2, factor=0.5):
    """
    Returns ReduceLROnPlateau scheduler.
    """
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=mode, factor=factor, patience=patience, verbose=True
    )
