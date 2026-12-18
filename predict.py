import json
import os
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# قراءة مسار الداتاسيت من متغير البيئة أو استخدام المجلد الافتراضي ./dataset
BASE_DIR = os.getenv("BASE_DIR", "./dataset")

with open("classes.json") as f:
    classes = json.load(f)


class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 43)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)


predictor_model = TrafficSignCNN().to(device)
predictor_model.load_state_dict(torch.load("best_traffic_sign_cnn.pth", map_location=device))
predictor_model.eval()

predict_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

test_df = pd.read_csv(os.path.join(BASE_DIR, "Test.csv"))


def predict_from_test(index):
    row = test_df.iloc[index]
    img_path = os.path.join(BASE_DIR, row["Path"])
    true_label = str(row["ClassId"])

    img = Image.open(img_path).convert("RGB")
    img_tensor = predict_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = predictor_model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    predicted_folder = classes[pred_idx.item()]

    print(f"True Class: '{true_label}' | Predicted: '{predicted_folder}' | Conf: {conf.item() * 100:.2f}%")
    plt.imshow(img)
    plt.title(f"True: {true_label} | Pred: {predicted_folder}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    for i in test_df.sample(5).index:
        predict_from_test(i)
