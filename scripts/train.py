"""SignSight training pipeline entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import torch
from signsight.config import CONFIG
from signsight.data import build_dataloaders
from signsight.evaluation import evaluate_model
from signsight.model import TrafficSignCNN
from signsight.trainer import train_model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_loader, validation_loader, test_loader, class_names = build_dataloaders()
    model = TrafficSignCNN(num_classes=len(class_names)).to(device)
    model, history = train_model(model=model, train_loader=train_loader,
        validation_loader=validation_loader, device=device,
        checkpoint_path=CONFIG.checkpoint_path, epochs=CONFIG.epochs,
        learning_rate=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay,
        patience=CONFIG.early_stopping_patience)
    CONFIG.classes_path.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.classes_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Saved model checkpoint to: {CONFIG.checkpoint_path}")
    print(f"Saved class mapping to: {CONFIG.classes_path}")
    if test_loader is not None:
        print("Final held-out test evaluation:")
        evaluate_model(model, test_loader, device, class_names=class_names)
    else:
        print("Test.csv not found; skipped final test evaluation.")
    return history

if __name__ == "__main__":
    main()
