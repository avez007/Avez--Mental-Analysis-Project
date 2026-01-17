import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score, f1_score, log_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from config import CFG, EMOTION_ID2NAME
from utils.system import set_all_seeds, setup_stability, get_device
from utils.data import load_data, build_vocab, TextDataset, make_loaders
from utils.plotting import plot_loss_curves, plot_accuracy_curves, plot_confusion_matrix, plot_roc_curves

# Model imports
from models.cnn import CNNText, CNNAttn
from models.rnn import BiLSTMAttn, AttnOnly, BiLSTMCNN
from models.transformer import SimpleTransformerEncoder
from training.workflow import fit_model_25epochs
from utils.caching import smart_cache
from predict_full import predict_full
from visualize_results import main as run_visualization

@smart_cache(filename_prefix="tfidf_baseline")
def run_tfidf_baseline(train_texts, y_train, val_texts, y_val, test_texts, test_y):
    print("\n=== Tuning TF-IDF LogReg ===")
    
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=3000, solver="lbfgs"))
    ])
    
    param_grid = {
        "tfidf__ngram_range": [(1,1), (1,2)],
        "tfidf__min_df": [1, 2, 5],
        "tfidf__max_features": [20000, 50000, None],
        "clf__C": [0.5, 1.0, 2.0, 4.0],
    }
    
    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="neg_log_loss", # Use log_loss to be consistent with NNs
        cv=3,
        n_jobs=(1 if pd.isna(pd.to_numeric("1")) else 1),
        verbose=1
    )
    
    gs.fit(train_texts, y_train)
    
    print(f"✅ Best TF-IDF params: {gs.best_params_}")
    print(f"✅ Best CV Score: {gs.best_score_:.4f}")
    
    best_model = gs.best_estimator_
    
    # Validation metrics
    val_probs = best_model.predict_proba(val_texts)
    val_loss = log_loss(y_val, val_probs)
    val_preds = best_model.predict(val_texts)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro")

    # Test metrics
    feature_names = best_model.named_steps["tfidf"].get_feature_names_out()
    print(f"✅ TF-IDF Vocab Size: {len(feature_names)}")
    
    y_test_pred = best_model.predict(test_texts)
    y_test_probs = best_model.predict_proba(test_texts)
    
    return {
        "model_name": "TF-IDF+LogReg",
        "best_epoch": 0,
        "best_val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_f1,
        "lr": 0, "weight_decay": 0, "dropout": 0, "batch_size": 0,
        "history": {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []},
        "y_test_true": test_y,
        "y_test_pred": y_test_pred,
        "y_test_probs": y_test_probs
    }



def save_error_analysis(test_df, y_true, y_pred, probs, label_names, model_name):
    """Saves a CSV with text, true label, predicted label, and probabilities."""
    df = test_df.copy()
    df["true_label"] = [label_names[i] for i in y_true]
    df["pred_label"] = [label_names[i] for i in y_pred]
    df["is_correct"] = df["true_label"] == df["pred_label"]
    
    # Add probabilities for each class
    for i, name in enumerate(label_names):
        if probs is not None and len(probs) == len(df):
             df[f"prob_{name}"] = probs[:, i]
            
    filename = Path(CFG.RUNS_DIR) / f"error_analysis_{model_name}.csv"
    df.to_csv(filename, index=False)
    print(f"✅ Saved error analysis to {filename}")

def main():
    # 1. Setup
    setup_stability()
    set_all_seeds(CFG.SEED)
    device = get_device()
    print(f"✅ Device: {device}")
    
    # 2. Data Loading
    print("⏳ Loading data...")
    train_df, val_df, test_df, label_to_id, label_names = load_data(CFG)
    
    # 3. Vocabulary & Datasets
    print("⏳ Building vocabulary...")
    vocab = build_vocab(train_df[CFG.TEXT_COL].tolist(), min_freq=CFG.MIN_FREQ)
    vocab_size = len(vocab)
    print(f"✅ Vocab size: {vocab_size}")
    
    # Create datasets (computes encodings)
    train_ds = TextDataset(train_df, vocab, CFG.MAX_LEN)
    val_ds = TextDataset(val_df, vocab, CFG.MAX_LEN)
    test_ds = TextDataset(test_df, vocab, CFG.MAX_LEN)
    
    # Class weights
    y_train = train_ds.y.numpy()
    counts = np.bincount(y_train, minlength=CFG.NUM_CLASSES).astype(np.float64)
    weights = counts.sum() / (len(counts) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"✅ Class weights: {class_weights.cpu().numpy()}")

    # 4. Model Registry
    # Define models to run. We use a dict of name -> (class, params_fn)
    def get_model_registry():
        return {
            "CNN": (CNNText, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, num_filters=128, dropout=0.3)),
            "BiLSTM+Attn": (BiLSTMAttn, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, hidden_dim=128, dropout=0.3)),
            "TransformerEnc": (SimpleTransformerEncoder, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, nhead=4, ff_dim=256, num_layers=2, dropout=0.2, max_len=CFG.MAX_LEN)),
            "Attn": (AttnOnly, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, dropout=0.3)),
            "BiLSTM+CNN": (BiLSTMCNN, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, hidden_dim=128, num_filters=128, dropout=0.3)),
            "CNN+Attn": (CNNAttn, lambda: dict(vocab_size=vocab_size, num_classes=CFG.NUM_CLASSES, emb_dim=128, num_filters=128, kernel_size=3, dropout=0.3)),
        }
    
    REGISTRY = get_model_registry()
    
    # 5. Grid Search / Training Loop
    results = []
    
    # Tuning Grid
    grid = []
    for lr in CFG.LR_GRID:
        for wd in CFG.WD_GRID:
            for dr in CFG.DROPOUT_GRID:
                for bs in CFG.BATCH_GRID:
                    grid.append({"lr": lr, "weight_decay": wd, "dropout": dr, "batch_size": bs})
    
    print(f"🔎 Starting Grid Search ({len(grid)} trials per model)...")

    # --- Run TF-IDF Baseline ---
    train_texts = train_df[CFG.TEXT_COL].astype(str).tolist()
    y_train_np = train_df["label_id"].values
    val_texts = val_df[CFG.TEXT_COL].astype(str).tolist()
    y_val_np = val_df["label_id"].values
    test_texts = test_df[CFG.TEXT_COL].astype(str).tolist()
    y_test_np = test_df["label_id"].values
    
    tfidf_res = run_tfidf_baseline(train_texts, y_train_np, val_texts, y_val_np, test_texts, y_test_np)
    results.append(tfidf_res)
    
    for model_name, (model_cls, params_fn) in REGISTRY.items():
        print(f"\n=== Tuning {model_name} ===")
        best_res = None
        
        for i, hp in enumerate(grid, 1):
            # Prepare arguments for cached function
            # We must pass EVERYTHING needed to uniquely identify the run
            base_params = params_fn()
            
            res = fit_model_25epochs(
                model_name=f"{model_name}_lr{hp['lr']}_wd{hp['weight_decay']}_dr{hp['dropout']}_bs{hp['batch_size']}",
                model_cls=model_cls,
                model_params=base_params,
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                batch_size=hp['batch_size'],
                lr=hp['lr'],
                weight_decay=hp['weight_decay'],
                dropout=hp['dropout'],
                epochs=CFG.EPOCHS,
                num_classes=CFG.NUM_CLASSES,
                class_weights=class_weights,
                label_smoothing=CFG.LABEL_SMOOTHING,
                grad_clip=CFG.GRAD_CLIP
            )
            
            results.append(res)
            
            print(f"[{i:02d}/{len(grid)}] {res['model_name']} | best_epoch={res['best_epoch']} val_loss={res['best_val_loss']:.4f} val_f1={res['val_macro_f1']:.4f} val_acc={res['val_acc']:.4f}")
            
            # Track best within this model type
            current_score = (res["best_val_loss"], -res["val_macro_f1"]) # Lower loss is better, higher F1 is better
            if best_res is None:
                best_res = res
                best_score = current_score
            else:
                best_prev_score = (best_res["best_val_loss"], -best_res["val_macro_f1"])
                if current_score < best_prev_score:
                    best_res = res
                    best_score = current_score

        print(f"🏆 Best {model_name}: val_loss={best_res['best_val_loss']:.4f}, f1={best_res['val_macro_f1']:.4f}")
        
    # 6. Comparison & Reporting
    results_df = pd.DataFrame(results)
    results_df.to_csv(Path(CFG.RUNS_DIR) / "tuning_results_all.csv", index=False)
    print("✅ Saved tuning results.")
    
    # Select overall best model
    best_overall = sorted(results, key=lambda x: (x["best_val_loss"], -x["val_macro_f1"]))[0]
    print(f"\n🏆🏆 OVERALL BEST MODEL: {best_overall['model_name']}")
    
    # 7. Generate Figures for Best Model
    print("📊 Generating figures for best model...")
    fig_dir = Path(CFG.RUNS_DIR) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    clean_name = best_overall['model_name'].replace(":", "_").replace(".", "p")
    
    plot_loss_curves(
        best_overall['history'], 
        f"Loss Curves - {best_overall['model_name']}", 
        fig_dir / f"loss_{clean_name}.png"
    )
    
    plot_accuracy_curves(
        best_overall['history'], 
        f"Accuracy Curves - {best_overall['model_name']}", 
        fig_dir / f"acc_{clean_name}.png"
    )
    
    plot_confusion_matrix(
        best_overall['y_test_true'], 
        best_overall['y_test_pred'], 
        label_names, 
        f"Confusion Matrix - {best_overall['model_name']}", 
        fig_dir / f"cm_{clean_name}.png"
    )
    
    plot_roc_curves(
        best_overall['y_test_true'], 
        best_overall['y_test_probs'], 
        label_names, 
        f"ROC Curves - {best_overall['model_name']}", 
        fig_dir / f"roc_{clean_name}.png"
    )
    
    print("\n📊 Classification Report (Best Model):")
    print(classification_report(best_overall['y_test_true'], best_overall['y_test_pred'], target_names=label_names))
    
    # 8. Error Analysis
    print("📊 Saving error analysis...")
    save_error_analysis(
        test_df, 
        best_overall['y_test_true'], 
        best_overall['y_test_pred'], 
        best_overall['y_test_probs'], 
        label_names, 
        clean_name
    )
    
    print("==== Finished Training & Evaluation ====")
    
    # 9. Run full prediction
    print("\n🚀 Running full dataset prediction...")
    try:
        predict_full()
    except Exception as e:
        print(f"❌ Prediction failed: {e}")

    # 10. Run visualization
    print("\n🚀 Running visualization report...")
    try:
        run_visualization()
    except Exception as e:
        print(f"❌ Visualization failed: {e}")

if __name__ == "__main__":
    main()
