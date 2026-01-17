from dataclasses import dataclass, asdict
import json
from pathlib import Path

@dataclass
class Config:
    # ---- Dataset ----
    DATA_PATH: str = "training.csv"
    TEXT_COL: str = "text"
    LABEL_COL: str = "label"
    NUM_CLASSES: int = 6

    # ---- Splits ----
    TEST_SIZE: float = 0.15
    VAL_SIZE: float = 0.15
    SEED: int = 42

    # ---- Tokenisation / vocab ----
    MAX_LEN: int = 100
    MIN_FREQ: int = 2

    # ---- Training ----
    EPOCHS: int = 25
    GRAD_CLIP: float = 1.0
    LABEL_SMOOTHING: float = 0.05

    # ---- Tuning grid ----
    LR_GRID: tuple = (3e-4, 1e-3)
    WD_GRID: tuple = (1e-4, 5e-4)
    DROPOUT_GRID: tuple = (0.2, 0.35)
    BATCH_GRID: tuple = (32, 64)

    # ---- Output ----
    RUNS_DIR: str = "runs"
    FIG_DPI: int = 220

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

# Instantiate default config
CFG = Config()

EMOTION_ID2NAME = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
