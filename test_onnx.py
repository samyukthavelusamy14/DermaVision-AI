
import onnxruntime as ort
import numpy as np

model_path = "models/skin_classifier.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

test_image = np.random.randn(
    1, 3, 224, 224
).astype(np.float32)

outputs = session.run(
    None,
    {input_name: test_image}
)

print("ONNX model loaded successfully!")
print("Input shape:", test_image.shape)
print("Output shape:", outputs[0].shape)
print("Model output:", outputs[0])
