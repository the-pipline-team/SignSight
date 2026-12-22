"""Training loop, checkpointing, and early stopping."""
from pathlib import Path
import torch
from torch import nn

def _validation_pass(model, data_loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        raise ValueError("Validation loader is empty.")
    return 100.0 * correct / total, total_loss / total

def train_model(model, train_loader, validation_loader, device, checkpoint_path,
                epochs=30, learning_rate=1e-3, weight_decay=1e-4, patience=5):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss, trigger_times = float("inf"), 0

    for epoch in range(epochs):
        model.train()
        running_loss, sample_count = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            sample_count += labels.size(0)
        train_loss = running_loss / max(sample_count, 1)
        val_accuracy, val_loss = _validation_pass(model, validation_loader, device, criterion)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        print(f"Epoch [{epoch + 1}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.2f}%")
        if val_loss < best_val_loss:
            best_val_loss, trigger_times = val_loss, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print(f"Early stopping at epoch {epoch + 1}.")
                break
    if not checkpoint_path.is_file():
        raise RuntimeError("Training finished without producing a model checkpoint.")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model, history
