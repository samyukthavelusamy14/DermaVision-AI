# DermaVision AI

An experimental AI-powered skin image classification application built using Python, MobileNetV2, ONNX Runtime and Streamlit.

## Features
- Upload a skin image
- Capture an image using a laptop camera
- Experimental acne and pigmentation classification
- Display prediction scores
- Generate and download a skin analysis report
- Run inference using ONNX Runtime

## Technologies
- Python
- Streamlit
- PyTorch
- MobileNetV2
- ONNX Runtime
- NumPy
- Pillow

## Model Information

The application uses a fine-tuned MobileNetV2 model trained using selected images from the SCIN (Skin Condition Image Network) dataset.

Supported classification labels:
- Acne
- Pigmentation (Post-Inflammatory Hyperpigmentation)

### Preliminary Evaluation
- Test accuracy: 71.79%
- Test images: 39
- Acne F1-score: 0.80
- Pigmentation F1-score: 0.52

These results are preliminary and based on a small, imbalanced test set. They do not establish clinical accuracy or reliability.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/samyukthavelusamy14/DermaVision-AI.git
cd DermaVision-AI
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r DermaVision-AI/requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run DermaVision-AI/app.py
```

## Limitations and Disclaimer

DermaVision AI is an educational experimental project, not a medical device or diagnostic tool. It classifies an image into one of two trained categories. It does not locate individual acne lesions or dark spots, assess overall skin health, or diagnose skin conditions.

Predictions may be inaccurate due to dataset size, class imbalance, image quality, lighting and natural skin variation. Do not use the results to make medical or treatment decisions. Consult a qualified dermatologist for skin concerns.

## Dataset Acknowledgement

Skin Condition Image Network (SCIN), DOI: https://doi.org/10.5281/zenodo.10819503.

Dataset images and case-level metadata are not included in this repository. Refer to the original dataset source and its licence and usage terms before downloading or redistributing any data.

## Author

Samyuktha P.V.

## Disclaimer

This project is developed for educational and portfolio purposes only.## Application Preview

![DermaVision AI application preview](assets/dermavision-demo.png)