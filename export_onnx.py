
import torch
import torch.nn as nn
import json

from pathlib import Path
from torchvision import models

# Device
device = torch.device("cpu")

# Load best trained checkpoint
checkpoint = torch.load(
    "models/best_model.pth",
    map_location=device
)

classes = checkpoint["classes"]

print("Model classes:", classes)

# Rebuild MobileNetV2
model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# Example input: one RGB image, 224 x 224
dummy_input = torch.randn(1, 3, 224, 224)

# Export ONNX
output_path = "models/skin_classifier.onnx"

torch.onnx.export(
    model,
    dummy_input,
    output_path,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=17,
    dynamo=False
)

# Save class names
with open("models/model_classes.json", "w") as file:
    json.dump(classes, file, indent=4)

print("\nONNX export completed!")
print("Saved:", output_path)
print("Classes saved:", classes)
