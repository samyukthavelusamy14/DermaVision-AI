# ✨ DermaVision AI

A beginner-friendly webcam-based computer-vision project built with Python, OpenCV and Streamlit.

## Features

- Capture a photo using a laptop camera
- Upload a JPG or PNG image
- Detect a face with OpenCV's Haar Cascade detector
- Highlight possible red/pink colour-pattern candidates
- Highlight dark-pixel candidates relative to the image
- Display a visual analysis summary
- Download a plain-text report

## Important limitations

This is an educational image-processing demo, **not a medical device or diagnostic AI model**. It does not reliably identify acne, pigmentation, skin type, hydration, or any skin disease. The highlighted regions are colour-based candidates and can be affected by lighting, camera quality, makeup, shadows, freckles and natural skin variation. Do not use the output to make treatment decisions. Consult a qualified dermatologist for medical concerns.

## Requirements

- Python 3.10 or newer
- A laptop with a webcam (optional if you upload an image)
- Internet connection for the initial package installation

## Installation

### 1. Download or clone this repository

```bash
git clone https://github.com/YOUR-USERNAME/DermaVision-AI.git
cd DermaVision-AI
```

If you downloaded the ZIP file, extract it and open the `DermaVision-AI` folder in VS Code.

### 2. Create a virtual environment

Windows:

```bash
py -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

A browser tab should open. If it does not, copy the local URL printed in the terminal (usually `http://localhost:8501`) into your browser.

## How to use

1. Select **Laptop camera** and take a photo, or choose **Upload a photo**.
2. Use a clear, front-facing image with soft, even lighting.
3. Review the highlighted colour-pattern candidates.
4. Read the visual observations.
5. Select **Download analysis report** to save a text report.

## Troubleshooting

- **Camera permission blocked:** Allow camera access for your browser in Windows or browser privacy settings, then refresh the app.
- **Camera unavailable:** Close other apps that may be using the webcam, or use the photo upload option.
- **No face detected:** Try a brighter, front-facing image without strong shadows.
- **Installation errors:** Confirm Python 3.10+ is installed and that your virtual environment is activated.

## Privacy

The app does not intentionally save uploaded/captured photos to disk or send them to an external AI service. Streamlit processes the image during the app session. Avoid using photos of anyone without their permission.

## Future improvements

- Add a clearly labelled manual skin-concern questionnaire
- Compare photos under consistent lighting (without interpreting changes as a diagnosis)
- Add a more carefully validated computer-vision model
- Add automated tests and accessibility improvements

## License

For learning and portfolio use. Add a license if you want to specify reuse permissions.
