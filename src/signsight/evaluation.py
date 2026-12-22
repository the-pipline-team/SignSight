"""Classification metrics and confusion-matrix reporting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def evaluate_model(model, data_loader, device, class_names=None, output_dir="results"):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for images, labels in data_loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    if not targets:
        raise ValueError("Cannot evaluate an empty data loader.")
    label_ids = list(range(len(class_names))) if class_names else None
    report = classification_report(targets, predictions, labels=label_ids,
        target_names=class_names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(targets, predictions, labels=label_ids)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(title="Traffic Sign Confusion Matrix", xlabel="Predicted class", ylabel="True class")
    axis.set_xticks(np.arange(len(matrix)))
    axis.set_yticks(np.arange(len(matrix)))
    if class_names:
        axis.set_xticklabels(class_names, rotation=90, fontsize=7)
        axis.set_yticklabels(class_names, fontsize=7)
    figure.tight_layout()
    figure.savefig(output_path / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    accuracy = accuracy_score(targets, predictions)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    return {"accuracy": accuracy, "classification_report": report,
            "confusion_matrix": matrix, "predictions": predictions, "targets": targets}
