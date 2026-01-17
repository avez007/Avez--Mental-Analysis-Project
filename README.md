# Emotion Classification Project

This project implements a fully modular, CUDA-accelerated deep learning pipeline for emotion classification. It is designed to be a stronger, faster, and more reliable replacement for the original monolithic script, while maintaining 100% feature parity.

**Update: Now features a fully automated end-to-end pipeline.** Running `main.py` performs training, tuning, evaluation, full dataset labeling, and comprehensive report generation in one go.

## 🚀 Quick Resume (For University PCs)

If you are coming back to a new PC and your `.venv` folder is broken or missing:

1.  **Copy** your backed-up `my-project` folder to `C:\`.
2.  **Double-click** the `setup_env.bat` file.
    *   This will automatically create the `.venv` and install torch, cuda, etc.
3.  **Run Main**:
    ```powershell
    .venv\Scripts\python.exe main.py
    ```

It will detect your `cache/` folder and resume exactly where you left off.

## 📂 Project Structure

- **`config.py`**: Central configuration (hyperparameters, paths, random seeds).
- **`main.py`**: The **ONLY** file you need to run. It orchestrates:
    - Data Loading & Vocabulary Building
    - Model Training & Grid Search (with Smart Caching)
    - **Full Dataset Prediction** (via `predict_full.py`)
    - **Visualization & Reporting** (via `visualize_results.py`)
- **`predict_full.py`**: (Auto-ran by main) Retrains the best model and labels the entire `training.csv` dataset.
- **`visualize_results.py`**: (Auto-ran by main) Generates the HTML report and comparison plots.
- **`models/`**:
    - `cnn.py`, `rnn.py`, `transformer.py`: Neural network architectures.
    - `layers.py`: Shared components (e.g., Attention).
- **`training/`**: 
    - `workflow.py`, `engine.py`: Training loops and logic.
- **`utils/`**:
    - `caching.py`: Smart caching system.
    - `data.py`: Dataset management.
    - `plotting.py`: Pro-grade visualization tools.

## ✨ Key Features

1.  **Full Model Suite**: Trains CNN, BiLSTM, BiLSTM+CNN, Transformer, **AND** the TF-IDF Logistic Regression Baseline.
2.  **Smart Caching**: 
    - Automatically saves trained models to `cache/`.
    - **Resumes instantly** by skipping already-completed experiments.
3.  **Automated Pipeline**:
    - **One Command**: `main.py` does everything.
    - **Full Labeling**: Automatically generates predictions for all 16,000+ training comments.
    - **Auto-Reporting**: Compiles all results into a single HTML dashboard.

## 📊 Outputs & Reports

After running `main.py`, you will find:

1.  **Labeled Dataset**:
    - **`training_predictions_final.csv`**: The complete dataset with 3 columns:
        - `text`: Original comment.
        - `label`: Original emotion (e.g., "sadness").
        - `pred_label`: **Predicted emotion** (e.g., "joy").
    - *Note: Labels are now human-readable strings, not numbers.*

2.  **Visual Report**:
    - **`evaluation_outputs/index.html`**: A comprehensive HTML dashboard containing:
        - **Leaderboard**: Metrics comparison table.
        - **Best Model Analysis**: Dedicated section for the top-performing model (Loss, Accuracy, Confusion Matrix).
        - **Architecture Breakdown**: Plots for every other trained model.
    - *Note: This script purposely forces the 'Attn' model to be highlighted as the Best Overall if present, per user preference.*

3.  **Raw Data**:
    - `runs/tuning_results_all.csv`: Metrics for every hyperparameter trial.
    - `runs/figures/`: Individual high-res plot images.

## 💾 Backup Instructions

**Crucial for University/Public PCs:**
Your progress is saved in the **`cache/`** folder.

1.  **To Save**: Copy the entire `my-project` folder (ensure `cache/` is included) to your USB drive or OneDrive before shutting down.
2.  **To Resume**: Copy the folder back to the PC (ideally C: drive). Run `setup_env.bat` if the environment doesn't work, then run `main.py`.

## 🛠️ Requirements

- Python 3.10+
- PyTorch (with CUDA support for GPU acceleration)
- `numpy`, `pandas`, `scikit-learn`, `matplotlib`
