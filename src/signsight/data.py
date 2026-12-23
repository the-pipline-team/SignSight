"""Dataset transforms and reproducible train/validation/test loaders."""
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from .config import CONFIG

def build_transforms(image_size: int = CONFIG.image_size):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        # Keep augmentations mild so traffic signs remain recognizable.
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    return train_transform, evaluation_transform

class TrafficSignTestDataset(Dataset):
    """GTSRB test split described by Test.csv."""
    def __init__(self, csv_path, transform=None, class_to_idx=None):
        self.class_to_idx = class_to_idx
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Test CSV not found: {self.csv_path}")
        self.root = self.csv_path.parent
        self.frame = pd.read_csv(self.csv_path)
        required = {"Path", "ClassId"}
        if not required.issubset(self.frame.columns):
            raise ValueError(f"{self.csv_path} must contain columns: {sorted(required)}")
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = self.root / str(row["Path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)
        class_id = str(int(row["ClassId"]))
        label = self.class_to_idx[class_id] if self.class_to_idx is not None else int(class_id)
        return image, label

def build_dataloaders(data_dir=CONFIG.data_dir, base_dir=CONFIG.base_dir,
                      batch_size=CONFIG.batch_size, num_workers=CONFIG.num_workers,
                      validation_size=CONFIG.validation_size, random_state=CONFIG.random_state,
                      include_test=True):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {data_dir}. Set DATA_DIR to the GTSRB Train folder.")
    train_transform, evaluation_transform = build_transforms()
    train_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    validation_dataset = datasets.ImageFolder(data_dir, transform=evaluation_transform)
    if len(train_dataset.classes) != CONFIG.num_classes:
        raise ValueError(f"Expected {CONFIG.num_classes} class folders, found {len(train_dataset.classes)}.")
    indices = list(range(len(train_dataset)))
    train_indices, validation_indices = train_test_split(
        indices, test_size=validation_size, random_state=random_state, stratify=train_dataset.targets
    )
    pin_memory = torch.cuda.is_available()
    options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
                   persistent_workers=num_workers > 0)
    train_loader = DataLoader(Subset(train_dataset, train_indices), shuffle=True, **options)
    validation_loader = DataLoader(Subset(validation_dataset, validation_indices), shuffle=False, **options)
    test_loader = None
    test_csv = Path(base_dir) / "Test.csv"
    if include_test and test_csv.is_file():
        test_dataset = TrafficSignTestDataset(test_csv, evaluation_transform,
                                              class_to_idx=train_dataset.class_to_idx)
        test_loader = DataLoader(test_dataset, shuffle=False, **options)
    return train_loader, validation_loader, test_loader, train_dataset.classes
