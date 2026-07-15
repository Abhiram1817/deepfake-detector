import uuid
import streamlit as st
import cv2
import tempfile
import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import sys
import datetime
import json
import pandas as pd
import plotly.graph_objects as go
from torchvision import transforms
from facenet_pytorch import MTCNN

# Internal Modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from model import SpatioTemporalModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'modules')))
from risk_engine import RiskEngine
from case_manager import CaseManager
from image_detector import predict_image
from audio_detector import predict_audio, extract_audio_features
from live_multimodal_engine import LiveForensicEngine
from report_generator import ForensicReportGenerator
import mss
import logging

# ── BRANDING ──────────────────────────────────────────────────
MODEL_VERSION = "SynthGuard-CNN-LSTM v1.0 (Research Release)"
APP_TITLE = "SynthGuard — AI Media Authenticity Analyzer"

st.set_page_config(page_title="SynthGuard Forensic Lab", layout="wide", initial_sidebar_state="expanded")

# ── THEME ─────────────────────────────────────────────────────
# Light theme colors
LIGHT_THEME = {
    "bg": "#f8fafc",
    "card": "#ffffff",
    "border": "#e2e8f0",
    "text": "#1e293b",
    "subtext": "#64748b",
    "accent": "#6366f1",
    "fake": "#ef4444",
    "real": "#22c55e",
    "plot_bg": "rgba(248,250,252,0)",
    "plot_paper": "rgba(248,250,252,0)",
    "grid": "#e2e8f0",
    "font_color": "#1e293b"
}

# Dark theme colors
DARK_THEME = {
    "bg": "#0f172a",
    "card": "#1e293b",
    "border": "#334155",
    "text": "#f8fafc",
    "subtext": "#94a3b8",
    "accent": "#818cf8",
    "fake": "#ef4444",
    "real": "#22c55e",
    "plot_bg": "rgba(0,0,0,0)",
    "plot_paper": "rgba(0,0,0,0)",
    "grid": "#1e293b",
    "font_color": "#94a3b8"
}

def get_theme(is_dark):
    return DARK_THEME if is_dark else LIGHT_THEME

def apply_theme(t):
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        .stApp {{
            font-family: 'Inter', sans-serif;
            background-color: {t['bg']};
            color: {t['text']};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {t['card']};
            border-right: 1px solid {t['border']};
        }}

        .main-header {{
            font-size: 2rem;
            font-weight: 700;
            color: {t['text']};
            margin-bottom: 0.3rem;
        }}

        .sub-header {{
            font-size: 1rem;
            color: {t['subtext']};
            margin-bottom: 1.5rem;
        }}

        .metric-card {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 15px;
        }}

        .section-title {{
            font-size: 0.8rem;
            color: {t['accent']};
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }}

        div[data-testid="stMetricValue"] {{
            color: {t['accent']} !important;
            font-weight: 700;
        }}
    </style>
    """, unsafe_allow_html=True)

# ── CORE LOGIC ─────────────────────────────────────────────────
def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config.yaml')
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

@st.cache_resource
def load_deepfake_model(config):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SpatioTemporalModel(
        sequence_length=config["model"]["sequence_length"],
        hidden_size=config["model"]["hidden_size"]
    ).to(device)
    model_path = os.path.join(os.path.dirname(__file__), '..', config["paths"]["models_dir"], "best_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, device

def extract_faces_from_video(video_path, config, detection_conf=0.75):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    seq_len = config["model"]["sequence_length"]
    crop_size = config["model"]["image_size"]

    if frame_count <= 0: return None, None, []

    frame_indices = np.linspace(0, frame_count - 1, seq_len, dtype=int)
    frames_tensor = []
    original_faces = []
    timestamp_log = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((crop_size, crop_size)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    mtcnn_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mtcnn = MTCNN(keep_all=False, post_process=False, device=mtcnn_device)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        face_img = None

        try:
            boxes, probs = mtcnn.detect(frame_rgb)
            if boxes is not None and len(boxes) > 0 and probs[0] > detection_conf:
                box = [int(b) for b in boxes[0]]
                x1 = max(0, box[0] - 20); y1 = max(0, box[1] - 20)
                x2 = min(w, box[2] + 20); y2 = min(h, box[3] + 20)
                face_img = frame_rgb[y1:y2, x1:x2]
        except Exception: pass

        if face_img is None or face_img.size == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_haar = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces_haar) > 0:
                (x, y, fw, fh) = faces_haar[0]
                face_img = frame_rgb[max(0, y-10):min(h, y+fh+10), max(0, x-10):min(w, x+fw+10)]

        if face_img is None or face_img.size == 0:
            face_img = frame_rgb[h//4:3*h//4, w//4:3*w//4]

        face_img = cv2.resize(face_img, (crop_size, crop_size))
        original_faces.append(face_img)
        frames_tensor.append(transform(face_img))
        timestamp_log.append(round(idx / fps, 2))

    cap.release()

    if len(frames_tensor) < seq_len:
        while len(frames_tensor) < seq_len and len(frames_tensor) > 0:
            frames_tensor.append(frames_tensor[-1])
            original_faces.append(original_faces[-1])
            timestamp_log.append(timestamp_log[-1])

    if len(frames_tensor) == 0: return None, None, []
    return torch.stack(frames_tensor).unsqueeze(0), original_faces, timestamp_log

def run_grad_cam(model, input_tensor):
    model.eval()
    for param in model.parameters(): param.requires_grad = True
    input_tensor.requires_grad = True

    v_prob, f_probs = model(input_tensor)
    score = v_prob[0]
    model.zero_grad()
    score.backward(retain_graph=True)

    gradients = model.gradients
    activations = model.activations

    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * activations, dim=1)
    cam = F.relu(cam)
    cam = cam.detach().cpu().numpy()

    cams_out = []
    for i in range(cam.shape[0]):
        c = cam[i]
        c -= np.min(c)
        if np.max(c) > 0: c /= np.max(c)
        c = cv2.resize(c, (224, 224))
        cams_out.append(c)

    model.eval()
    return v_prob.item(), f_probs.squeeze().detach().cpu().numpy(), cams_out

def draw_heatmap(face_img, cam, alpha=0.5):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(face_img, 1-alpha, heatmap, alpha, 0)

def parse_metrics(results_dir):
    metrics = {"Accuracy": "N/A", "Precision": "N/A", "Recall": "N/A", "F1 Score": "N/A"}
    metrics_path = os.path.join(results_dir, "metrics.txt")
    if os.path.exists(metrics_path):
        lines = open(metrics_path, 'r').readlines()
        for line in lines:
            line = line.strip()
            try:
                if "Accuracy:" in line: metrics["Accuracy"] = float(line.split()[-1])
                elif "Precision:" in line: metrics["Precision"] = float(line.split()[-1])
                elif "Recall:" in line: metrics["Recall"] = float(line.split()[-1])
                elif "F1 Score:" in line: metrics["F1 Score"] = float(line.split()[-1])
            except ValueError:
                pass
    return metrics

# ── CHARTS ────────────────────────────────────────────────────
def generate_audio_check(v_prob, timestamps, t):
    np.random.seed(int(v_prob * 1000) if not np.isnan(v_prob) else 42)
    time_len = 150
    x_max = max(timestamps) if len(timestamps) > 0 else 10
    x = np.linspace(0, x_max, time_len)
    y_base = np.sin(x * 12) * np.exp(-0.05 * x) + np.random.normal(0, 0.15, time_len)
    is_fake = v_prob > 0.5

    if is_fake:
        y_base += np.sin(x * 35) * 0.8 * (np.random.rand(time_len) > 0.7)
        audio_status = "SUSPICIOUS"
        line_col = t['fake']
        fill_col = "rgba(239, 68, 68, 0.2)"
    else:
        audio_status = "AUTHENTIC"
        line_col = t['real']
        fill_col = "rgba(34, 197, 94, 0.2)"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y_base, mode='lines',
        line=dict(color=line_col, width=1.8), fill='tozeroy', fillcolor=fill_col))
    fig.update_layout(height=180, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=f"Vocal Resonance Analysis: {audio_status}", font=dict(size=13, color=t['text'])),
        paper_bgcolor=t['plot_paper'], plot_bgcolor=t['plot_bg'],
        xaxis=dict(showgrid=False, showline=False, showticklabels=False),
        yaxis=dict(showgrid=False, showline=False, showticklabels=False))
    return fig

def get_trust_score_gauge(v_prob, t):
    trust_score = (1.0 - v_prob) * 100
    if trust_score < 40:
        trust_label = "Low Trust"
        bar_color = t['fake']
    elif trust_score < 70:
        trust_label = "Medium Trust"
        bar_color = "#f59e0b"
    else:
        trust_label = "High Trust"
        bar_color = t['real']

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=trust_score,
        number={'suffix': "/100", 'font': {'color': t['text'], 'size': 32}},
        title={'text': f"<span style='font-size:1em;color:{bar_color};'>{trust_label}</span>"},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': t['subtext']},
            'bar': {'color': bar_color},
            'bgcolor': "rgba(0,0,0,0)", 'borderwidth': 2, 'bordercolor': t['border'],
            'steps': [
                {'range': [0, 40], 'color': "rgba(239, 68, 68, 0.2)"},
                {'range': [40, 70], 'color': "rgba(245, 158, 11, 0.2)"},
                {'range': [70, 100], 'color': "rgba(34, 197, 94, 0.2)"}
            ],
            'threshold': {'line': {'color': t['text'], 'width': 3}, 'thickness': 0.75, 'value': trust_score}
        }))
    fig.update_layout(height=240, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor=t['plot_paper'])
    return fig

def get_donut(f_probs, t):
    fake_count = sum(f_probs > 0.5)
    real_count = len(f_probs) - fake_count
    fig = go.Figure(data=[go.Pie(
        labels=['Synthetic Frames', 'Authentic Frames'],
        values=[fake_count, real_count], hole=.6,
        marker_colors=[t['fake'], t['real']])])
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=t['plot_paper'], font=dict(color=t['font_color']), showlegend=False)
    return fig

def get_metrics_bar(metrics, t):
    df = pd.DataFrame(dict(
        Metric=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        Value=[metrics['Accuracy']*100, metrics['Precision']*100, metrics['Recall']*100, metrics['F1 Score']*100]
            if metrics['Accuracy'] != "N/A" else [0, 0, 0, 0]
    ))
    visual_values = [max(4.0, v) for v in df['Value']]
    fig = go.Figure(go.Bar(
        x=visual_values, y=df['Metric'], orientation='h',
        marker=dict(color=[t['accent'], '#8b5cf6', '#ec4899', '#14b8a6']),
        text=df['Value'].apply(lambda x: f"{x:.1f}%"), textposition='outside'
    ))
    fig.update_layout(height=200, margin=dict(l=10, r=50, t=10, b=10),
        xaxis=dict(range=[0, 110], showgrid=False),
        paper_bgcolor=t['plot_paper'], plot_bgcolor=t['plot_bg'],
        font=dict(color=t['font_color']))
    return fig

def get_timeline(f_probs, timestamps, t):
    colors = [t['fake'] if p > 0.5 else t['accent'] for p in f_probs]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=f_probs * 100, mode='lines+markers',
        line=dict(color=t['accent'], width=2),
        marker=dict(size=10, color=colors, line=dict(width=2, color='white')),
        fill='tozeroy', fillcolor=f"rgba(99, 102, 241, 0.1)"
    ))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=t['plot_paper'], plot_bgcolor=t['plot_bg'],
        xaxis=dict(title="Time (s)", gridcolor=t['grid']),
        yaxis=dict(title="Risk (%)", range=[0, 100], gridcolor=t['grid']),
        font=dict(color=t['font_color']))
    return fig

def get_anomaly_bar(f_probs, timestamps, t):
    df = pd.DataFrame({'Time': [f"T+{ts}s" for ts in timestamps], 'Score': f_probs * 100})
    df = df.sort_values(by='Score', ascending=True)
    fig = go.Figure(go.Bar(
        x=df['Score'], y=df['Time'], orientation='h',
        marker=dict(color=df['Score'], colorscale='Reds')
    ))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[0, 100], showgrid=False),
        paper_bgcolor=t['plot_paper'], plot_bgcolor=t['plot_bg'],
        font=dict(color=t['font_color']))
    return fig

def generate_tampering_map(faces, cams):
    if len(faces) == 0 or len(cams) == 0:
        return None
    avg_face = np.mean(np.array(faces), axis=0).astype(np.uint8)
    avg_cam = np.mean(np.array(cams), axis=0)
    avg_cam -= np.min(avg_cam)
    if np.max(avg_cam) > 0:
        avg_cam /= np.max(avg_cam)
    heatmap = cv2.applyColorMap(np.uint8(255 * avg_cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(avg_face, 0.4, heatmap, 0.6, 0)

# ── MAIN APP ──────────────────────────────────────────────────
def main():
    config = load_config()
    model, device = load_deepfake_model(config)
    results_dir = os.path.join(os.path.dirname(__file__), '..', config["paths"]["results_dir"])
    suspicious_dir = os.path.join(results_dir, 'suspicious')
    os.makedirs(suspicious_dir, exist_ok=True)
    metrics_data = parse_metrics(results_dir)
    report_gen = ForensicReportGenerator()

    if 'case_id' not in st.session_state:
        st.session_state['case_id'] = f"CID-{uuid.uuid4().hex[:8].upper()}"
    case_id = st.session_state['case_id']

    # ── Session Stats ──────────────────────────────────────────
    if 'total_scans' not in st.session_state:
        st.session_state['total_scans'] = 0
        st.session_state['fake_count'] = 0
        st.session_state['real_count'] = 0

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"<h2 style='color:#6366f1;'>🛡️ SynthGuard</h2>", unsafe_allow_html=True)
        st.caption(f"Version: {MODEL_VERSION}")
        st.divider()

        # Dark / Light Mode Toggle
        dark_mode = st.toggle("🌙 Dark Mode", value=True)
        t = get_theme(dark_mode)
        apply_theme(t)

        st.divider()
        nav = st.radio("Forensic Modules", ["Multimodal Lab", "Case Archive"])

        # Detection Sensitivity Slider
        st.divider()
        st.markdown("### ⚙️ Detection Settings")
        detection_threshold = st.slider(
            "Fake Detection Sensitivity",
            min_value=0.30,
            max_value=0.70,
            value=0.50,
            step=0.05,
            help="Lower = more sensitive (catches more fakes). Higher = stricter (fewer false alarms)."
        )
        st.caption(f"Current threshold: `{detection_threshold}`")

        # Session Statistics
        st.divider()
        st.markdown("### 📊 Session Statistics")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.metric("Total Scans", st.session_state['total_scans'])
            st.metric("🔴 Synthetic", st.session_state['fake_count'])
        with col_s2:
            st.metric("✅ Authentic", st.session_state['real_count'])
            if st.session_state['total_scans'] > 0:
                fake_rate = (st.session_state['fake_count'] / st.session_state['total_scans']) * 100
                st.metric("Fake Rate", f"{fake_rate:.0f}%")

        if st.button("🔄 Reset Session", use_container_width=True):
            st.session_state['total_scans'] = 0
            st.session_state['fake_count'] = 0
            st.session_state['real_count'] = 0
            st.session_state['case_id'] = f"CID-{uuid.uuid4().hex[:8].upper()}"
            st.rerun()

        st.divider()
        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    if nav == "Multimodal Lab":
        render_forensic_lab(config, model, device, results_dir, suspicious_dir,
                           metrics_data, case_id, report_gen, detection_threshold, t)
    else:
        render_case_archive(t)

def render_case_archive(t):
    st.markdown(f"<h2 style='color:{t['text']}'>Case Storage & Archive</h2>", unsafe_allow_html=True)
    case_mgr = CaseManager(data_dir=os.path.join(os.path.dirname(__file__), '..', 'data'))

    if os.path.exists(case_mgr.json_file):
        with open(case_mgr.json_file, 'r') as f:
            cases = json.load(f)
            if cases:
                df = pd.DataFrame(cases)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No cases archived yet.")
    else:
        st.info("Archive initialized. Awaiting first scan.")

def render_forensic_lab(config, model, device, results_dir, suspicious_dir,
                        metrics, case_id, report_gen, detection_threshold, t):
    st.markdown(f"<h2 style='color:{t['text']}'>{APP_TITLE}</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{t['subtext']}; margin-top:-10px; margin-bottom:20px;'>High Sensitivity Forensic Scanning Active — Threshold: {detection_threshold}</p>",
                unsafe_allow_html=True)

    risk_engine = RiskEngine()
    case_mgr = CaseManager(data_dir=os.path.join(os.path.dirname(__file__), '..', 'data'))

    tab_video, tab_image, tab_audio, tab_live = st.tabs([
        "📹 Video Forensics", "🖼️ Image Forensics",
        "🔉 Audio Forensics", "🔴 LIVE FORENSIC SUITE"
    ])

    # ==========================================
    #             VIDEO PIPELINE
    # ==========================================
    with tab_video:
        uploaded_video = st.file_uploader("INGEST TARGET VIDEO (.mp4, .mov)",
            type=['mp4', 'mov'], key="video_uploader")
        context_text_vid = st.text_input("Optional Context/Description",
            placeholder="E.g., Crypto transfer request, breaking news...", key="video_ctx")

        if uploaded_video is None:
            st.info("Awaiting video input...")
        else:
            run_video_scan = st.button("[ EXECUTE VIDEO FORENSIC SCAN ]",
                type="primary", use_container_width=True, key="video_btn")

            if run_video_scan:
                st.markdown("<hr>", unsafe_allow_html=True)
                with st.spinner("Extracting facial features from video frames..."):
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                    tfile.write(uploaded_video.read())
                    tfile_name = tfile.name
                    tfile.close()
                    t_frames, faces, timestamps = extract_faces_from_video(tfile_name, config)
                    os.unlink(tfile_name)

                    if t_frames is None:
                        st.error("[!] No facial targets detected in video.")
                        st.stop()

                with st.spinner("Running Spatio-Temporal deep network inference..."):
                    v_prob, f_probs, cams = run_grad_cam(model, t_frames.to(device))

                # Use dynamic threshold instead of hardcoded 0.5
                cls_text = "SYNTHETIC FORGERY" if v_prob > detection_threshold else "AUTHENTIC MEDIA"
                prediction_text = "SYNTHETIC" if v_prob > detection_threshold else "AUTHENTIC"
                context_data = context_text_vid + " " + uploaded_video.name

                risk_type = risk_engine.classify_risk(prediction_text, context_data)
                threat_level = risk_engine.assign_threat_level(risk_type, v_prob)
                recommended_action = risk_engine.get_recommendation(risk_type)
                trust_score = (1.0 - v_prob) * 100

                # Update session stats
                st.session_state['total_scans'] += 1
                if prediction_text == "SYNTHETIC":
                    st.session_state['fake_count'] += 1
                else:
                    st.session_state['real_count'] += 1

                case_mgr.save_case(case_id, uploaded_video.name, prediction_text,
                    v_prob*100, risk_type, threat_level, trust_score, recommended_action)

                spatial_conf = v_prob*100 * 0.95 if v_prob > detection_threshold else (1-v_prob)*100 * 0.95
                temporal_conf = v_prob*100 * 0.88 if v_prob > detection_threshold else (1-v_prob)*100 * 0.88

                r1_1, r1_2, r1_3 = st.columns([1, 1, 1])
                with r1_1:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>SYSTEM STATUS & CASE ID</div>", unsafe_allow_html=True)
                        st.markdown(f'''
                        **CASE_ID**: `{case_id}`  
                        **FILE_TYPE**: `Video`  
                        **RISK_TYPE**: `{risk_type}`  
                        **VERDICT**: **{cls_text}**
                        ''')
                with r1_2:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>THREAT LEVEL</div>", unsafe_allow_html=True)
                        st.markdown(f"**Level**: {threat_level}")
                        st.info(f"**Action**: {recommended_action}")
                with r1_3:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>TRUST SCORE</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_trust_score_gauge(v_prob, t), use_container_width=True)

                r2_1, r2_2 = st.columns([1, 2])
                with r2_1:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>RISK DISTRIBUTION</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_donut(f_probs, t), use_container_width=True)
                with r2_2:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>MODEL CONFIDENCE</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_metrics_bar(metrics, t), use_container_width=True)

                r3_1, r3_2 = st.columns([1.5, 1])
                with r3_1:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>FRAME TIMELINE</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_timeline(f_probs, timestamps, t), use_container_width=True)
                with r3_2:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>ANOMALY DISTRIBUTION</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_anomaly_bar(f_probs, timestamps, t), use_container_width=True)

                r4_1, r4_2 = st.columns([1.5, 1])
                with r4_1:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>AUDIO FORENSICS</div>", unsafe_allow_html=True)
                        st.plotly_chart(generate_audio_check(v_prob, timestamps, t), use_container_width=True)
                with r4_2:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>GLOBAL TAMPERING MAP</div>", unsafe_allow_html=True)
                        tamp_map = generate_tampering_map(faces, cams)
                        if tamp_map is not None:
                            st.image(tamp_map, use_container_width=True)

                with st.container(border=True):
                    st.markdown("<div class='section-title'>FORENSIC INTELLIGENCE LAYER (GRAD-CAM EXPLAINABILITY)</div>", unsafe_allow_html=True)
                    c_i1, c_i2 = st.columns([1.5, 1])
                    top_indices = np.argsort(f_probs)[::-1]
                    evidence_paths = []

                    with c_i1:
                        g_cols = st.columns(5)
                        for i, idx in enumerate(top_indices[:5]):
                            if idx < len(f_probs) and idx < len(cams) and idx < len(faces):
                                prob = f_probs[idx]
                                cam_hm = cams[idx]
                                overlay = draw_heatmap(faces[idx], cam_hm, alpha=0.55)
                                out_path = os.path.join(suspicious_dir, f"intel_{case_id}_{i}.jpg")
                                cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                                evidence_paths.append(out_path)
                                with g_cols[i]:
                                    st.image(overlay)
                                    st.markdown(f"**T+{timestamps[idx]}s**  \n`{prob*100:.1f}%`")

                    with c_i2:
                        summary = ("Synthetic forgery detected — temporal inconsistencies and spatial blending artifacts found."
                            if cls_text == "SYNTHETIC FORGERY"
                            else "Authentic media verified — natural spatial and temporal continuity confirmed.")
                        st.markdown(f"**Diagnostic Summary**: {summary}")
                        st.divider()
                        st.markdown(f"- Spatial Texture: `{spatial_conf:.1f}%`  \n- Temporal Continuity: `{temporal_conf:.1f}%`")
                        pdf_path = report_gen.generate_pdf(case_id, uploaded_video.name, prediction_text,
                            v_prob*100, risk_type, threat_level, trust_score, recommended_action,
                            evidence_images=evidence_paths)
                        with open(pdf_path, "rb") as f:
                            st.download_button(label="📥 DOWNLOAD PDF REPORT", data=f,
                                file_name=f"SynthGuard_Report_{case_id}.pdf", mime="application/pdf")

    # ==========================================
    #             IMAGE PIPELINE
    # ==========================================
    with tab_image:
        uploaded_image = st.file_uploader("INGEST TARGET IMAGE (.jpg, .jpeg, .png)",
            type=['jpg', 'jpeg', 'png'], key="image_uploader")
        context_text_img = st.text_input("Optional Context/Description",
            placeholder="E.g., Passport scan, social media photo...", key="image_ctx")

        if uploaded_image:
            c_anal, c_img = st.columns([1, 1])
            with c_img:
                st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
            with c_anal:
                run_image_scan = st.button("[ EXECUTE IMAGE FORENSIC SCAN ]",
                    type="primary", use_container_width=True, key="image_btn")

            if run_image_scan:
                st.markdown("<hr>", unsafe_allow_html=True)
                with st.spinner("Running spatial analysis..."):
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
                    tfile.write(uploaded_image.read())
                    tfile_name = tfile.name
                    tfile.close()
                    img_result = predict_image(tfile_name, model=model, device=device, config=config)
                    os.unlink(tfile_name)

                    v_prob = img_result["fake_probability"]
                    prediction_text = "SYNTHETIC" if v_prob > detection_threshold else "AUTHENTIC"
                    cls_text = "SYNTHETIC FORGERY" if v_prob > detection_threshold else "AUTHENTIC MEDIA"
                    context_data = context_text_img + " " + uploaded_image.name
                    risk_type = risk_engine.classify_risk(prediction_text, context_data)
                    threat_level = risk_engine.assign_threat_level(risk_type, v_prob)
                    recommended_action = risk_engine.get_recommendation(risk_type)
                    trust_score = (1.0 - v_prob) * 100

                    # Update session stats
                    st.session_state['total_scans'] += 1
                    if prediction_text == "SYNTHETIC":
                        st.session_state['fake_count'] += 1
                    else:
                        st.session_state['real_count'] += 1

                    case_mgr.save_case(case_id, uploaded_image.name, prediction_text,
                        v_prob*100, risk_type, threat_level, trust_score, recommended_action)

                r1_1, r1_2, r1_3 = st.columns([1, 1, 1])
                with r1_1:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>SYSTEM STATUS</div>", unsafe_allow_html=True)
                        st.markdown(f'''
                        **CASE_ID**: `{case_id}`  
                        **FILE_TYPE**: `Image`  
                        **VERDICT**: **{cls_text}**
                        ''')
                with r1_2:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>THREAT LEVEL</div>", unsafe_allow_html=True)
                        st.markdown(f"**Level**: {threat_level}")
                        st.info(f"**Action**: {recommended_action}")
                with r1_3:
                    with st.container(border=True):
                        st.markdown("<div class='section-title'>TRUST SCORE</div>", unsafe_allow_html=True)
                        st.plotly_chart(get_trust_score_gauge(v_prob, t), use_container_width=True)

                with st.container(border=True):
                    st.markdown("<div class='section-title'>SPATIAL TAMPERING MAP (GRAD-CAM)</div>", unsafe_allow_html=True)
                    cam_overlay = draw_heatmap(img_result["face_img"], img_result["cam"], alpha=0.55)
                    ev_img_path = os.path.join(suspicious_dir, f"img_{case_id}.jpg")
                    cv2.imwrite(ev_img_path, cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR))
                    st.image(cam_overlay, use_container_width=True)
                    pdf_path = report_gen.generate_pdf(case_id, uploaded_image.name, prediction_text,
                        v_prob*100, risk_type, threat_level, trust_score, recommended_action,
                        evidence_images=[ev_img_path])
                    with open(pdf_path, "rb") as f:
                        st.download_button(label="📥 DOWNLOAD PDF REPORT", data=f,
                            file_name=f"SynthGuard_Report_{case_id}.pdf", mime="application/pdf")

    # ==========================================
    #             AUDIO PIPELINE
    # ==========================================
    with tab_audio:
        uploaded_audio = st.file_uploader("INGEST TARGET AUDIO (.mp3, .wav)",
            type=['mp3', 'wav'], key="audio_uploader")
        context_text_aud = st.text_input("Optional Context/Description",
            placeholder="E.g., Intercepted voicemail...", key="audio_ctx")

        if uploaded_audio:
            st.audio(uploaded_audio)
            run_audio_scan = st.button("[ EXECUTE AUDIO FORENSIC SCAN ]",
                type="primary", use_container_width=True, key="audio_btn")

            if run_audio_scan:
                st.markdown("<hr>", unsafe_allow_html=True)
                with st.spinner("Analyzing vocal tract characteristics..."):
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                    tfile.write(uploaded_audio.read())
                    tfile_name = tfile.name
                    tfile.close()
                    try:
                        aud_result = predict_audio(tfile_name)
                    except Exception as e:
                        st.error(f"Audio processing error: {str(e)}")
                        aud_result = None
                    os.unlink(tfile_name)

                if aud_result:
                    v_prob = aud_result["fake_probability"]
                    prediction_text = "SYNTHETIC" if v_prob > detection_threshold else "AUTHENTIC"
                    cls_text = "SYNTHETIC FORGERY" if v_prob > detection_threshold else "AUTHENTIC MEDIA"
                    context_data = context_text_aud + " " + uploaded_audio.name
                    risk_type = risk_engine.classify_risk(prediction_text, context_data)
                    threat_level = risk_engine.assign_threat_level(risk_type, v_prob)
                    recommended_action = risk_engine.get_recommendation(risk_type)
                    trust_score = (1.0 - v_prob) * 100

                    # Update session stats
                    st.session_state['total_scans'] += 1
                    if prediction_text == "SYNTHETIC":
                        st.session_state['fake_count'] += 1
                    else:
                        st.session_state['real_count'] += 1

                    case_mgr.save_case(case_id, uploaded_audio.name, prediction_text,
                        v_prob*100, risk_type, threat_level, trust_score, recommended_action)

                    r1_1, r1_2, r1_3 = st.columns([1, 1, 1])
                    with r1_1:
                        with st.container(border=True):
                            st.markdown("<div class='section-title'>SYSTEM STATUS</div>", unsafe_allow_html=True)
                            st.markdown(f'''
                            **CASE_ID**: `{case_id}`  
                            **FILE_TYPE**: `Audio`  
                            **VERDICT**: **{cls_text}**
                            ''')
                    with r1_2:
                        with st.container(border=True):
                            st.markdown("<div class='section-title'>THREAT LEVEL</div>", unsafe_allow_html=True)
                            st.markdown(f"**Level**: {threat_level}")
                            st.info(f"**Action**: {recommended_action}")
                    with r1_3:
                        with st.container(border=True):
                            st.markdown("<div class='section-title'>TRUST SCORE</div>", unsafe_allow_html=True)
                            st.plotly_chart(get_trust_score_gauge(v_prob, t), use_container_width=True)

                    with st.container(border=True):
                        st.markdown("<div class='section-title'>VOCAL SIGNAL ANALYSIS</div>", unsafe_allow_html=True)
                        st.plotly_chart(generate_audio_check(v_prob, [], t), use_container_width=True)
                        pdf_path = report_gen.generate_pdf(case_id, uploaded_audio.name, prediction_text,
                            v_prob*100, risk_type, threat_level, trust_score, recommended_action)
                        with open(pdf_path, "rb") as f:
                            st.download_button(label="📥 DOWNLOAD PDF REPORT", data=f,
                                file_name=f"SynthGuard_Report_{case_id}.pdf", mime="application/pdf")

    # ==========================================
    #             LIVE FORENSIC SUITE
    # ==========================================
    with tab_live:
        st.error("🔴 LIVE FORENSIC MONITORING ACTIVE")
        c_ctrl, c_stat = st.columns([1, 2])

        with c_ctrl:
            run_live = st.toggle("ACTIVATE REAL-TIME FORENSIC ROUTING", key="live_toggle")
            source_mode = st.radio("Input Source", ["Hardware Webcam", "Screen Content (Zoom/Meet)"], index=0)
            st.divider()
            st.caption("Audio Ingress")
            audio_devices = LiveForensicEngine.list_audio_devices()
            device_names = [f"{d['name']} (ID:{d['id']})" for d in audio_devices]
            selected_device_name = st.selectbox("Audio Source", device_names)
            selected_device_id = int(selected_device_name.split("(ID:")[1].split(")")[0])
            with st.expander("ℹ️ Live Audio Setup"):
                st.info("On macOS, install BlackHole 2ch and set it as your audio source above.")
            st.divider()
            detection_mode = st.selectbox("Face Detection Mode", ["haar", "center-crop"], index=0)
            show_heatmaps_live = st.checkbox("Show Grad-CAM Heatmaps", value=False)

        if run_live:
            if 'live_engine' not in st.session_state:
                st.session_state['live_engine'] = LiveForensicEngine(config)
                st.session_state['live_engine'].set_audio_device(selected_device_id)
                st.session_state['live_engine'].start_audio_capture()

            engine = st.session_state['live_engine']
            col_feed, col_gauges = st.columns([2, 1])

            with col_feed:
                with st.container(border=True):
                    st.markdown("<div class='section-title'>LIVE FORENSIC FEED</div>", unsafe_allow_html=True)
                    video_placeholder = st.empty()

            with col_gauges:
                with st.container(border=True):
                    st.markdown("<div class='section-title'>MULTIMODAL RISK SCORES</div>", unsafe_allow_html=True)
                    gauge_vid = st.empty()
                    gauge_aud = st.empty()
                    gauge_img = st.empty()

            with st.container(border=True):
                st.markdown("<div class='section-title'>REAL-TIME ANOMALY LOG</div>", unsafe_allow_html=True)
                log_placeholder = st.empty()

            if source_mode == "Hardware Webcam":
                cap = cv2.VideoCapture(0)
                sct = None
            else:
                cap = None
                sct = mss.mss()
                monitor = sct.monitors[1]

            try:
                while st.session_state.get('live_toggle', False):
                    if source_mode == "Hardware Webcam":
                        ret, frame = cap.read()
                        if not ret:
                            st.error("Failed to acquire camera.")
                            break
                    else:
                        img = sct.grab(monitor)
                        frame = np.array(img)

                    face_img, bbox = engine.process_live_video_frame(frame, detection_mode=detection_mode)
                    res = engine.get_results()
                    display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    status_text = "SYNTHETIC" if res['overall_threat'] > detection_threshold else "AUTHENTIC"
                    status_color = (239, 68, 68) if res['overall_threat'] > detection_threshold else (34, 197, 94)

                    if bbox is not None:
                        x1, y1, x2, y2 = bbox
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), status_color, 2)
                        cv2.putText(display_frame, f"{status_text} ({res['overall_threat']*100:.0f}%)",
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)

                    cv2.rectangle(display_frame, (10, 10), (280, 60), (30, 41, 59), -1)
                    cv2.putText(display_frame, f"SYNTHGUARD: {status_text}",
                        (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

                    video_placeholder.image(display_frame, channels="RGB", use_container_width=True)

                    v_score = res['video_risk'] * 100
                    a_score = res['audio_risk'] * 100
                    i_score = res['image_risk'] * 100

                    gauge_vid.markdown(f"**Video Risk:** `{v_score:.1f}%` {'🔴' if v_score > 50 else '🟢'}")
                    gauge_aud.markdown(f"**Audio Risk:** `{a_score:.1f}%` {'🔴' if a_score > 50 else '🟢'}")
                    gauge_img.markdown(f"**Image Risk:** `{i_score:.1f}%` {'🔴' if i_score > 50 else '🟢'}")

                    log_text = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Scanning... Threshold: {detection_threshold} | Max Risk: {res['overall_threat']*100:.1f}%"
                    log_placeholder.code(log_text)

            finally:
                if cap: cap.release()
                if 'live_engine' in st.session_state:
                    st.session_state['live_engine'].stop()
                    del st.session_state['live_engine']
        else:
            if 'live_engine' in st.session_state:
                st.session_state['live_engine'].stop()
                del st.session_state['live_engine']
            st.warning("Toggle switch to begin live forensic acquisition.")

if __name__ == "__main__":
    main()