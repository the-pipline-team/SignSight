# SignSight

A PyTorch-based Convolutional Neural Network (CNN) for classifying images across 43 classes.

## Code Overview

The training script loads images using `torchvision.datasets.ImageFolder` from the path specified by the `DATA_DIR` environment variable (defaulting to `./dataset/Train`), performs a stratified 80/20 train/validation split, trains a custom 3-block CNN (`TrafficSignCNN`), evaluates on the validation set after each epoch, and saves the best model weights along with the class list.

## Dataset Path Configuration

By default, the script looks for the training data in `./dataset/Train`. You can override this using the `DATA_DIR` environment variable without modifying the code:

- **Local (default):** Place the dataset in `./dataset/Train` and run the script normally.
- **Colab:**
  ```bash
  DATA_DIR=/content/dataset/Train python train.py
  ```
- **Kaggle:**
  ```bash
  DATA_DIR=/kaggle/input/gtsrb-german-traffic-sign/Train python train.py
  ```

## Data Preprocessing & Augmentation

### Training Transforms
- `Resize((64, 64))`
- `RandomRotation(15)`
- `RandomAffine(degrees=0, translate=(0.1, 0.1))`
- `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)`
- `ToTensor()`
- `RandomErasing(p=0.5, scale=(0.02, 0.15))`
- `Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`

### Validation Transforms
- `Resize((64, 64))`
- `ToTensor()`
- `Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`

## Data Splitting & Loading
- **Split**: `sklearn.model_selection.train_test_split` with `test_size=0.2`, `random_state=42`, and `stratify=targets`.
- **DataLoader Settings** (Train & Validation):
  - `batch_size=128`
  - `num_workers=2`
  - `pin_memory=True`
  - `persistent_workers=True`
  - `shuffle=True` for training, `shuffle=False` for validation.

## Model Architecture (`TrafficSignCNN`)
- **Conv Block 1**: `Conv2d(3, 32, kernel_size=3, padding=1)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2, 2)`
- **Conv Block 2**: `Conv2d(32, 64, kernel_size=3, padding=1)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2, 2)`
- **Conv Block 3**: `Conv2d(64, 128, kernel_size=3, padding=1)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2, 2)`
- **Classifier**: `Flatten` -> `Linear(128 * 8 * 8, 256)` -> `ReLU` -> `Dropout(0.5)` -> `Linear(256, 43)`

## Training Configuration
- **Device**: `cuda` if available, otherwise `cpu`.
- **Loss Function**: `nn.CrossEntropyLoss()`
- **Optimizer**: `torch.optim.Adam` (`lr=0.001`, `weight_decay=1e-4`)
- **Scheduler**: `torch.optim.lr_scheduler.ReduceLROnPlateau` (`mode='min'`, `factor=0.5`, `patience=3`)
- **Epochs**: `30`
- **Early Stopping**: `patience=5` based on validation loss.

## Outputs
- `best_traffic_sign_cnn.pth`: Model state dictionary saved whenever validation loss improves.
- `classes.json`: Class folder names from `full_train_dataset.classes`.

## Requirements
```bash
pip install -r requirements.txt
```

## Results
<img width="467" height="436" alt="result2" src="https://github.com/user-attachments/assets/70419853-ee5c-4d16-b4e1-329c60108184" />
<img width="437" height="436" alt="result1" src="https://github.com/user-attachments/assets/720255be-8a5e-4ab1-990b-28a36540d219" />



## Colab
you can try instantly with no need to download anything from this colab notebook!
https://colab.research.google.com/drive/1bvioW9DBHxudKVDzYRgOt7TGR-1A6hlh?usp=sharing

