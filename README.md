# 🛡️ SynthGuard — AI Media Authenticity Analyzer

A tri-modal deepfake detection system that analyzes **Audio, Image, and Video** inputs using Spatio-Temporal Deep Learning to identify AI-generated synthetic media.

## 📌 What it does

SynthGuard takes any video, image, or audio file and tells you whether it's real or synthetically generated (deepfake). It uses a **CNN + LSTM architecture** to analyze spatial features across video frames over time, and generates **Grad-CAM heatmaps** to visually show exactly where in the frame manipulation was detected.

## 🛠️ Tech Stack

- **Python & PyTorch** — Core deep learning framework
- **CNN + LSTM** — Spatial feature extraction + temporal sequence analysis
- **MTCNN** — Face detection and cropping from video frames
- **Grad-CAM** — Explainability heatmaps for tampered region visualization
- **OpenCV** — Video processing and frame extraction
- **Streamlit** — Interactive forensic dashboard
- **Docker** — Containerized deployment

## ✨ Features

- **Tri-modal detection** — Supports Video, Image, and Audio analysis
- **Frame-by-frame confidence scoring** — Pinpoints exact timestamps where manipulation occurred
- **Grad-CAM explainability** — Visual heatmaps highlighting suspicious regions
- **Dark / Light mode** — Toggle between themes
- **Adjustable detection sensitivity** — Slide between 0.3 and 0.7 threshold
- **Session statistics** — Tracks total scans, synthetic detections, and authentic verifications
- **PDF forensic reports** — Downloadable case reports with evidence
- **Live forensic suite** — Real-time deepfake detection via webcam or screen capture
- **Case archive** — Stores all past scan results

## 📂 Project Structure

```
deepfake-detector/
├── configs/
│   └── config.yaml                  # Model hyperparameters and paths
├── data/
│   ├── raw/                         # Input real/fake MP4 videos
│   └── processed/                   # Extracted face-cropped frames
├── dashboard/
│   └── app.py                       # SynthGuard Streamlit dashboard
├── src/
│   ├── dataset_inspector.py         # Dataset validation + dummy data generator
│   ├── preprocessing_pipeline.py    # Frame extraction using MTCNN + OpenCV
│   ├── dataset_loader.py            # PyTorch data loader
│   ├── model.py                     # CNN + LSTM architecture
│   ├── train.py                     # Model training script
│   └── evaluate.py                  # Accuracy, Precision, F1, AUC metrics
├── models/                          # Saved model weights
├── results/                         # Evaluation logs
└── requirements.txt
```

## ⚙️ How to Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/Abhiram1817/deepfake-detector.git
cd deepfake-detector
```

**2. Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**3. Inspect dataset and generate dummy data if needed**
```bash
python src/dataset_inspector.py
python src/preprocessing_pipeline.py
```

**4. Train the model**
```bash
python src/train.py
```

**5. Launch the dashboard**
```bash
streamlit run dashboard/app.py
```

## 🔬 How the Model Works

```
Input Video → Frame Extraction (OpenCV)
           → Face Detection (MTCNN)
           → CNN Feature Extraction (ResNeXt50)
           → LSTM Temporal Sequence Analysis
           → Binary Classification (Real / Fake)
           → Grad-CAM Heatmap Generation
```

## 📊 Model Performance

Trained on the DeepfakeAI Video Recognition dataset. Evaluation metrics including Accuracy, Precision, Recall, and F1-Score are computed via `src/evaluate.py` and displayed live on the dashboard.

## 🐳 Docker Support

```bash
docker build -t synthguard .
docker run -p 8501:8501 synthguard
```
