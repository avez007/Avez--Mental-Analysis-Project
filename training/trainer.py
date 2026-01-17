import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

class Trainer:
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        for X, y in train_loader:
            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            
            output = self.model(X)
            # Handle tuple output (common in attention models used in this repo)
            if isinstance(output, tuple):
                output = output[0]
                
            loss = self.loss_fn(output, y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)

    def evaluate(self, val_loader):
        self.model.eval()
        y_true, y_pred = [], []
        total_loss = 0 # Optional, but good to track
        
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(self.device), y.to(self.device)
                output = self.model(X)
                if isinstance(output, tuple):
                    output = output[0]
                
                loss = self.loss_fn(output, y)
                total_loss += loss.item()
                
                preds = output.argmax(dim=1)
                y_true.extend(y.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        acc = accuracy_score(y_true, y_pred)
        
        return {
            "val_loss": avg_loss,
            "macro_f1": macro_f1,
            "accuracy": acc
        }
