import streamlit as st
import io
import os
import sys
import base64
from PIL import Image
import onnxruntime as ort
import asyncio
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# Ensure the root directory is in sys.path for imports
sys.path.append(os.getcwd())

from backend.main.core.ocr import run_ocr
from backend.main.core.models import load_models_on_startup, models

# --- Page Config ---
st.set_page_config(
    page_title="Advanced CRNN-CTC OCR",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS for Premium Look ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3em;
        background-color: #4F46E5;
        color: white;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #4338CA;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    .result-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 2rem;
    }
    .ocr-header {
        font-family: 'Inter', sans-serif;
        color: #111827;
        font-weight: 800;
        text-align: center;
        margin-bottom: 2rem;
    }
    .confidence-high { color: #059669; font-weight: bold; }
    .confidence-medium { color: #D97706; font-weight: bold; }
    .confidence-low { color: #DC2626; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# --- Model Loading ---
@st.cache_resource
def get_models():
    # Load CRAFT via async if not already loaded
    if "craft" not in models:
        asyncio.run(load_models_on_startup())
    
    # Load Recognition model (ONNX)
    model_path = os.path.join("backend", "models", "model.onnx")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    ort_session = ort.InferenceSession(model_path)
    return ort_session

# --- Title Section ---
st.markdown("<h1 class='ocr-header'>🔍 CRNN-CTC OCR Processor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #6B7280; font-size: 1.1rem;'>Upload scanned or printed text for high-accuracy recognition.</p>", unsafe_allow_html=True)

# Sidebar info
with st.sidebar:
    st.info("### About the Pipeline")
    st.markdown("""
    - **Detection**: [Hezar AI](https://github.com/hezarai) CRAFT model.
    - **Recognition**: Custom CRNN-CTC trained on large datasets.
    - **Decoding**: Hybrid Greedy + Beam Search strategy.
    """)

# Load business logic
try:
    ort_session = get_models()
except Exception as e:
    st.error(f"Failed to initialize models: {e}")
    st.stop()

# --- Main Interface ---
col_up, col_res = st.columns([1, 1], gap="large")

with col_up:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Drop your image here or browse", 
        type=["jpg", "jpeg", "png"],
        help="Supported formats: PNG, JPG, JPEG"
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Current Upload", width=600)
        
        if st.button("🚀 Process OCR"):
            with st.spinner("Analyzing text layout and recognizing characters..."):
                try:
                    results = run_ocr(image, ort_session)
                    st.session_state['ocr_results'] = results
                    st.success("Recognition complete!")
                except Exception as e:
                    st.error(f"Analysis failed: {e}")

with col_res:
    st.markdown("### ✨ Results")
    if 'ocr_results' in st.session_state:
        results = st.session_state['ocr_results']
        
        # Display annotated image
        st.image(results["image"], caption="Detections & Confidence", use_column_width=True)
        
        # Display Text
        st.markdown("#### 📝 Extracted Paragraph")
        st.text_area("", results["paragraph"], height=200, disabled=False)
        
        # Statistics
        avg_conf = np.mean([l["confidence"] for l in results["lines"]]) if results["lines"] else 0
        conf_class = "confidence-high" if avg_conf > 0.85 else "confidence-medium" if avg_conf > 0.7 else "confidence-low"
        
        st.markdown(f"**Average Confidence:** <span class='{conf_class}'>{avg_conf:.1%}</span>", unsafe_allow_html=True)
        
        # Download link
        txt_data = results["paragraph"]
        b64 = base64.b64encode(txt_data.encode()).decode()
        href = f'<a href="data:file/txt;base64,{b64}" download="ocr_result.txt" style="text-decoration: none;"><button style="width: 100%; border-radius: 8px; margin-top: 10px; background-color: #10B981; color: white; border: none; padding: 10px; font-weight: bold; cursor: pointer;">💾 Download result.txt</button></a>'
        st.markdown(href, unsafe_allow_html=True)
    else:
        st.info("Results will appear here once processing is finished.")

