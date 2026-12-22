"""Central configuration for SignSight."""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def project_path(environment_variable: str, default_path: str) -> Path:
    path = Path(os.getenv(environment_variable, default_path))
    return path if path.is_absolute() else PROJECT_ROOT / path

@dataclass(frozen=True)
class Config:
    data_dir: Path = project_path("DATA_DIR", "dataset/Train")
    base_dir: Path = project_path("BASE_DIR", "dataset")
    checkpoint_path: Path = project_path("CHECKPOINT_PATH", "models/best_traffic_sign_cnn.pth")
    classes_path: Path = project_path("CLASSES_PATH", "assets/classes.json")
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
