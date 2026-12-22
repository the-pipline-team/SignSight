"""Central configuration for SignSight."""
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    data_dir: Path = Path(os.getenv("DATA_DIR", "./dataset/Train"))
    base_dir: Path = Path(os.getenv("BASE_DIR", "./dataset"))
    checkpoint_path: Path = Path(os.getenv("CHECKPOINT_PATH", "./checkpoints/best_traffic_sign_cnn.pth"))
    classes_path: Path = Path(os.getenv("CLASSES_PATH", "./classes.json"))
    image_size: int = 64
    num_classes: int = 43
    batch_size: int = int(os.getenv("BATCH_SIZE", "128"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "2"))
    epochs: int = int(os.getenv("EPOCHS", "30"))
    learning_rate: float = float(os.getenv("LEARNING_RATE", "0.001"))
    weight_decay: float = 1e-4
    validation_size: float = 0.2
    random_state: int = 42
    early_stopping_patience: int = 5

CONFIG = Config()
