import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from pathlib import Path

def save_fig(fig, path, dpi=220):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"✅ Saved figure: {path}")
    plt.close(fig)

def plot_loss_curves(history, title, filename):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig = plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_fig(fig, filename)

def plot_accuracy_curves(history, title, filename):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig = plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_fig(fig, filename)


def plot_confusion_matrix(y_true, y_pred, label_names, title, filename, normalize=True):
    cm = confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
    fig = plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", vmin=0.0, vmax=1.0 if normalize else None)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(label_names))
    plt.xticks(tick_marks, label_names, rotation=45, ha="right")
    plt.yticks(tick_marks, label_names)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            txt = f"{val:.2f}" if normalize else f"{val}"
            plt.text(j, i, txt, ha="center", va="center", 
                     color="white" if val > thresh else "black")
    
    plt.tight_layout()
    save_fig(fig, filename)

def plot_roc_curves(y_true, probs, label_names, title, filename):
    n_classes = len(label_names)
    y_bin = label_binarize(y_true, classes=range(n_classes))
    
    fig = plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label_names[i]} (AUC={roc_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    save_fig(fig, filename)
