# 🛡️ DeepFake Detector

A multimodal deepfake detection system that analyzes Audio, Image, and Video inputs using Spatio-Temporal Deep Learning (CNN + LSTM) to identify AI-generated synthetic media.

## Tech Stack
- Python, PyTorch, OpenCV, MTCNN, Streamlit

## Features
- Tri-modal detection — Audio, Image and Video
- Frame-by-frame confidence scoring
- Grad-CAM heatmaps showing where manipulation occurred
- Interactive Streamlit dashboard

## How to Run
```bash
pip install -r requirements.txt
python src/preprocessing_pipeline.py
python src/train.py
streamlit run dashboard/app.py
```
