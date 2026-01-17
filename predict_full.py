import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

from config import CFG, EMOTION_ID2NAME
from utils.system import set_all_seeds, setup_stability, get_device
from utils.data import load_data, build_vocab, TextDataset
from models.rnn import AttnOnly

# Hyperparameters for the "Best" Attn model found
BEST_PARAMS = {
    "lr": 0.001,
    "weight_decay": 0.0001,
    "dropout": 0.35,
    "batch_size": 32,
    "epochs": 25
}

def predict_full():
    print("Starting full dataset labelling with 'Attn' model...")
    
    # 1. Setup
    setup_stability()
    set_all_seeds(CFG.SEED)
    device = get_device()
    print(f"Device: {device}")
    
    # 2. Load ALL data
    # We want to label the original 'training.csv' (all rows).
    # load_data splits it, but we can reconstruct or just load raw.
    # To ensure consistent vocab, we should use the same load procedure or build vocab same way.
    # Let's load raw first to keep all rows together.
    
    print("Loading full dataset...")
    # Fix: Use default separator (comma) as the file is comma-separated.
    # Config already has path. Defaults deal with header 'text,label'.
    df = pd.read_csv(CFG.DATA_PATH)
    print(f"Loaded {len(df)} rows.")
    
    # Validation split is still needed for training to stop overfitting/check caching 
    # but here we are just blindly retraining for 25 epochs as per the result we found.
    # actually, to train properly we need the same train/val split so the result is valid
    # BUT the user wants predictions for *all* comments. 
    # So we will:
    # 1. Train on the Train split (as before) to get the model weights.
    # 2. Predict on the Full dataframe.
    
    train_df, val_df, test_df, label_to_id, label_names = load_data(CFG)
    
    # FIX: Map labels to IDs for the full dataset so TextDataset can work
    df["label_id"] = df[CFG.LABEL_COL].astype(str).map(label_to_id)
    
    print("Building vocabulary...")
    # Vocab built from TRAIN only to avoid leakage, same as original exp
    vocab = build_vocab(train_df[CFG.TEXT_COL].tolist(), min_freq=CFG.MIN_FREQ)
    vocab_size = len(vocab)
    print(f"Vocab size: {vocab_size}")
    
    # 3. Prepare Datasets
    # Training dataset
    train_ds = TextDataset(train_df, vocab, CFG.MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BEST_PARAMS["batch_size"], shuffle=True)
    
    # Full dataset for inference
    full_ds = TextDataset(df, vocab, CFG.MAX_LEN)
    full_loader = DataLoader(full_ds, batch_size=BEST_PARAMS["batch_size"]*2, shuffle=False)
    
    # 4. Model Setup
    model = AttnOnly(
        vocab_size=vocab_size,
        num_classes=CFG.NUM_CLASSES,
        emb_dim=128,
        dropout=BEST_PARAMS["dropout"]
    )
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=BEST_PARAMS["lr"], weight_decay=BEST_PARAMS["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss().to(device)
    
    # 5. Retrain
    print(f"Retraining Attn model for {BEST_PARAMS['epochs']} epochs...")
    model.train()
    
    for epoch in range(1, BEST_PARAMS["epochs"] + 1):
        total_loss = 0
        for inputs, labels in train_loader:
             inputs, labels = inputs.to(device), labels.to(device)
             
             optimizer.zero_grad()
             outputs = model(inputs)
             loss = criterion(outputs, labels)
             loss.backward()
             torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
             optimizer.step()
             total_loss += loss.item()
             
        if epoch % 5 == 0:
            print(f"   Epoch {epoch}/{BEST_PARAMS['epochs']} - Loss: {total_loss/len(train_loader):.4f}")
            
    print("Training complete.")
    
    # 6. Inference on FULL dataset
    print("Generating predictions for full dataset...")
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for inputs, labels in full_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            
    # Map IDs back to Names
    # 1. Map predicted IDs to Names
    # Note: label_names might be numeric if training.csv has numeric labels.
    # So we MUST use EMOTION_ID2NAME to get the string names.
    df["pred_label"] = [EMOTION_ID2NAME[p] for p in all_preds]
    
    # 2. Map original 'label' column (numbers) to Names
    # The 'label' column in training.csv is numeric (0..5). 
    # Use EMOTION_ID2NAME from config for direct mapping to be strictly safe.
    df["label"] = df["label"].map(EMOTION_ID2NAME)
    
    # 3. Select only requested columns
    final_df = df[["text", "label", "pred_label"]]
    
    # 7. Save
    output_path = "training_predictions_final.csv"
    try:
        final_df.to_csv(output_path, index=False)
        print(f"Saved full predictions to: {output_path}")
        print("   Columns: text, label, pred_label")
        print(f"   Example: {final_df.iloc[0].values}")
    except Exception as e:
        print(f"FAILED to save CSV: {e}")


if __name__ == "__main__":
    predict_full()
