
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load test dataset
test_data = datasets.ImageFolder(
    "dataset/processed/test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

# Load saved checkpoint
checkpoint = torch.load(
    "models/best_model.pth",
    map_location=device
)

classes = checkpoint["classes"]

# Create MobileNetV2 architecture
model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

# Predictions
actual = []
predicted = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

# Evaluation
accuracy = accuracy_score(actual, predicted)

print("\n===== TEST RESULTS =====")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        actual,
        predicted,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)

print("\n===== CONFUSION MATRIX =====")

print(
    confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(classes)))
    )
)

print("\nEvaluation completed!")
