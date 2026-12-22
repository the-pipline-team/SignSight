"""Run SignSight evaluation without retraining the model."""
import torch

from config import CONFIG
from data import build_dataloaders
from evaluation import evaluate_model
from model import TrafficSignCNN


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, _, test_loader, class_names = build_dataloaders()

    if test_loader is None:
        raise FileNotFoundError(
            f"Test.csv was not found under {CONFIG.base_dir}. "
            "Evaluation requires the held-out test dataset."
        )

    if not CONFIG.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint was not found: {CONFIG.checkpoint_path}. "
            "Train the model first by running: python main.py"
        )

    model = TrafficSignCNN(num_classes=len(class_names)).to(device)
    state_dict = torch.load(
        CONFIG.checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)

    results = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        class_names=class_names,
    )

    print(f"Evaluation accuracy: {results['accuracy'] * 100:.2f}%")
    print("Classification report:")
    for class_name, metrics in results["classification_report"].items():
        if isinstance(metrics, dict):
            print(
                f"{class_name}: "
                f"precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, "
                f"f1-score={metrics['f1-score']:.4f}, "
                f"support={int(metrics['support'])}"
            )

    print(f"Confusion matrix saved to: results/confusion_matrix.png")


if __name__ == "__main__":
    main()
