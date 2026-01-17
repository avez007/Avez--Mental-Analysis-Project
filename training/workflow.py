import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from utils.caching import smart_cache
from utils.system import get_device
from training.engine import train_one_epoch, eval_one_epoch
from utils.data import make_loaders

@smart_cache()
def fit_model_25epochs(model_name, model_cls, model_params, train_ds, val_ds, test_ds, batch_size, lr, weight_decay, dropout, epochs, num_classes, class_weights=None, label_smoothing=0.0, grad_clip=None):
    """
    Train a model for a fixed number of epochs.
    Results are cached based on arguments (including model params and hyperparameters).
    """
    device = get_device()
    
    # Instantiate model
    model = model_cls(**model_params)
    
    # Deterministic dropout setting
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = dropout
            
    model = model.to(device)
    
    # Loaders
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {k: [] for k in ["train_loss","val_loss","train_acc","val_acc","train_macro_f1","val_macro_f1","lr"]}
    
    best_val_loss = float("inf")
    best_epoch = None
    best_state_dict = None
    
    print(f"🚀 Training {model_name} on {device}...")
    
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device, grad_clip)
        va_loss, va_acc, va_f1, _, _, _ = eval_one_epoch(model, val_loader, criterion, device)
        
        scheduler.step()
        
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_macro_f1"].append(tr_f1)
        history["val_macro_f1"].append(va_f1)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        
        if va_loss < best_val_loss:
            best_val_loss = float(va_loss)
            best_epoch = int(epoch)
            best_state_dict = model.state_dict() # Keep in memory
            
    # Load best weights for final eval
    if best_state_dict:
        model.load_state_dict(best_state_dict)
        
    # Final eval
    _, _, _, y_test_true, y_test_pred, y_test_probs = eval_one_epoch(model, test_loader, criterion, device)
    val_loss, val_acc, val_f1, *_ = eval_one_epoch(model, val_loader, criterion, device)
    
    # We return a dictionary that is pickle-able
    return {
        "model_name": model_name,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "best_val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "val_macro_f1": float(val_f1),
        "history": history,
        "y_test_true": y_test_true,
        "y_test_pred": y_test_pred,
        "y_test_probs": y_test_probs,
        # We generally don't cache the model weights in the result dict to save space, 
        # but you could if needed. We return key metrics for plotting.
    }
