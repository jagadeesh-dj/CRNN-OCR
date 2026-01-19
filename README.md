# 🔍 Advanced CRNN-CTC OCR Application

<div align="center">

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=black)
![ONNX](https://img.shields.io/badge/ONNX-grey?style=for-the-badge&logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)

</div>

A robust, production-ready Optical Character Recognition (OCR) system featuring a dual-interface architecture: a premium **Streamlit** dashboard for end-user interaction and a high-performance **FastAPI** backend for programmatic access.

The pipeline integrates advanced Deep Learning models, combining **CRAFT** (via Hezar AI) for precise text detection and a custom **CRNN** (CNN + BiLSTM) with **CTC Loss** for accurate text recognition, optimized with **ONNX Runtime** for efficient inference.

---

## 🚀 Key Features

- **Dual-Interface System**:
    - **Streamlit Web App**: A modern, responsive UI for easy image uploads, visualization, and data export.
    - **FastAPI Backend**: A scalable REST API endpoint for integration into other software systems.
- **Advanced OCR Pipeline**:
    - **Detection**: Utilizes the robust **CRAFT** model to localize text regions with high precision.
    - **Recognition**: Deploys a **CRNN** architecture trained with CTC loss to recognize text within detected regions.
    - **Hybrid Retrieval**: Implements a sophisticated decoding strategy merging Greedy and Beam Search for optimal results.
- **Performance Optimized**:
    - **ONNX Runtime**: The recognition model is exported to ONNX for accelerated inference on CPU/GPU.
    - **Asynchronous Processing**: Efficient model loading and handling.
- **Production Ready**:
    - **Docker Support**: Full containerization for reproducible deployments.
    - **Modular Architecture**: Clean separation of concerns (Core Logic, Backend, UI).

---

## 📂 Project Structure

```
├── app.py                # Main Streamlit Application (Frontend)
├── Dockerfile            # Docker configuration
├── requirements.txt      # Project dependencies
├── backend
│   ├── main
│   │   ├── app.py        # FastAPI Application (Backend API)
│   │   └── core
│   │       ├── models.py # Model loading logic
│   │       ├── ocr.py    # Core OCR pipeline implementation
│   │       └── utils.py  # Image processing & utility functions
│   ├── models
│   │   └── model.onnx    # Optimized CRNN recognition model
│   └── notebook
│       └── ocr.ipynb     # Model training & experimentation notebook
```

---

## 🛠️ Technical Stack

- **Frameworks**: [Streamlit](https://streamlit.io/), [FastAPI](https://fastapi.tiangolo.com/)
- **Core ML**: [PyTorch](https://pytorch.org/), [ONNX Runtime](https://onnxruntime.ai/)
- **OCR Models**: [Hezar](https://github.com/hezarai/hezar) (CRAFT), Custom CRNN
- **Image Processing**: [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/)

---

## 🏁 Getting Started

### Prerequisites

- Python 3.9+
- Pip package manager

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd crnn-ctc-ocr
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/MacOS
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🖥️ Running the Application

### Option 1: Streamlit Dashboard (GUI)

For a visual interface to upload images and see results:

```bash
streamlit run app.py
```
Access the app at `http://localhost:8501`.

### Option 2: FastAPI Backend (API)

To run the REST API server:

```bash
python backend/main/app.py
# Or with uvicorn directly:
# uvicorn backend.main.app:app --host 0.0.0.0 --port 8000
```
Access the API docs at `http://localhost:8000/docs`.

**API Usage Example**:
POST to `/predict/image` with an image file.

---

## 🐳 Docker Deployment

Build and run the application in a container:

1.  **Build the image:**
    ```bash
    docker build -t ocr-app .
    ```

2.  **Run the container:**
    ```bash
    docker run -p 8501:8501 ocr-app
    ```

---

## 🧠 Model Training

The training workflow is documented in `backend/notebook/ocr.ipynb`.
1.  **Train**: Use the notebook to train the CRNN model on your dataset.
2.  **Export**: The notebook includes steps to export the trained PyTorch model to `model.onnx`.
3.  **Deploy**: Place the exported `model.onnx` into `backend/models/` to be picked up by the application.