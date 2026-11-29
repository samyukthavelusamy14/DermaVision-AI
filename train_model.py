
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import MobileNet_V2_Weights

from pathlib import Path

# --------------------------------
# 1. SETTINGS
# --------------------------------

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# --------------------------------
# 2. IMAGE TRANSFORMATIONS
# --------------------------------

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

validation_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------
# 3. LOAD DATASETS
# --------------------------------

train_data = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_data = datasets.ImageFolder(
    DATA_DIR / "validation",
    transform=validation_transform
)

print("\nClasses:", train_data.classes)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))

# --------------------------------
# 4. BALANCE TRAINING SAMPLES
# --------------------------------

class_counts = torch.bincount(
    torch.tensor(train_data.targets)
)

class_weights = 1.0 / class_counts.float()

sample_weights = [
    class_weights[label].item()
    for label in train_data.targets
]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# --------------------------------
# 5. LOAD PRETRAINED MOBILENETV2
# --------------------------------

print("\nLoading pretrained MobileNetV2...")

model = models.mobilenet_v2(
    weights=MobileNet_V2_Weights.DEFAULT
)

# Freeze the pretrained feature extractor
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Replace final classifier
model.classifier[1] = nn.Linear(
    model.last_channel,
    len(train_data.classes)
)

model = model.to(device)

# --------------------------------
# 6. LOSS AND OPTIMIZER
# --------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------
# 7. TRAINING
# --------------------------------

best_val_loss = float("inf")

print("\n===== TRAINING STARTED =====")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    # --------------------------------
    # 8. VALIDATION
    # --------------------------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_total += labels.size(0)
            val_correct += (
                predictions == labels
            ).sum().item()

    val_loss /= len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    # Save the best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": train_data.classes
            },
            MODEL_DIR / "best_model.pth"
        )

        print("Best model saved!")

print("\n===== TRAINING COMPLETED =====")
print("Best validation loss:", best_val_loss)
print("Model saved at: models/best_model.pth")
