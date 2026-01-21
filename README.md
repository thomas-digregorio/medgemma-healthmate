# 🩺 HealthMate - Medical Assistant Powered by MedGemma

HealthMate is an intelligent medical assistant application that leverages Google's MedGemma model to provide medical advice and answer health-related questions. The application supports both text-based queries and medical image analysis, making it a versatile tool for healthcare consultations.

### Application Interface

![HealthMate Interface](screenshot.png)

### Lab Report Analysis Example

![Lab Report Analysis](screenshot-lab-analysis.png)

## Features

- **Medical Q&A**: Ask medical questions and receive detailed, AI-powered responses
- **Image Analysis**: Upload medical images (X-rays, lab results, skin conditions, etc.) for analysis
- **Conversational Interface**: Chat-based UI with conversation history
- **GPU-Accelerated**: Leverages CUDA-enabled GPUs for fast inference
- **Model Optimization**: Uses 4-bit quantization for efficient memory usage

## Architecture

The application follows a client-server architecture:

- **Backend**: FastAPI server (`backend/`) that hosts the MedGemma model
- **Frontend**: Streamlit web application (`frontend/`) providing the user interface
- **Model**: Google's MedGemma 1.5 4B Instruct model (4-bit quantized)

## Requirements

### Hardware
- **GPU Required**: CUDA-compatible GPU with at least 8GB VRAM
- NVIDIA GPU with CUDA support

### Software
- Python 3.8+
- CUDA Toolkit 12.8+
- PyTorch with CUDA support

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/thomas-digregorio/medgemma-healthmate.git
cd medgemma-healthmate
```

### 2. Set Up Backend Environment

```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Note**: The backend requires CUDA-enabled PyTorch. The requirements file includes the PyTorch index URL for CUDA 12.8. If you need a different CUDA version, adjust accordingly.

### 4. Configure Environment Variables (Optional)

Create a `.env` file in the project root based on `.env.example`:

```bash
cp .env.example .env
# Then edit .env with your actual values
```

This is optional for basic usage, but recommended if you want to use Weights & Biases logging.

### 3. Set Up Frontend Environment

```bash
cd ../frontend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 5. Verify GPU Availability

Before running the application, ensure your GPU is detected:

```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")
```

## Usage

### 1. Start the Backend Server

```bash
cd backend
python main.py
```

The server will:
- Initialize the MedGemma model (this may take a few minutes on first run)
- Start the FastAPI server on `http://localhost:8000`
- Enable Weights & Biases logging for monitoring

### 2. Start the Frontend Application

In a new terminal:

```bash
cd frontend
streamlit run app.py
```

The Streamlit app will open in your browser at `http://localhost:8501`.

### 3. Using the Application

1. **Text-Only Queries**: Simply type your medical question in the chat input
2. **Image-Based Queries**: 
   - Upload a medical image using the sidebar file uploader
   - Ask your question in the chat input
   - The model will analyze both the image and text prompt

**Example Queries:**
- "What's the first line defense against eczema on the feet and elbows?"
- "What medical advice would a doctor have for me after looking at these labs?" (with lab report image)

## Project Structure

```
med_gemma/
├── backend/
│   ├── main.py              # FastAPI server with chat endpoint
│   ├── model_invoker.py     # MedGemma model wrapper and inference logic
│   ├── requirements.txt     # Backend dependencies
│   └── wandb/               # Weights & Biases logs
├── frontend/
│   ├── app.py               # Streamlit UI application
│   └── requirements.txt     # Frontend dependencies
├── screenshot.png           # Application interface screenshot
├── screenshot-lab-analysis.png  # Lab report analysis example
└── README.md                # This file
```

## Key Components

### Backend (`backend/model_invoker.py`)

The `MedGemmaInvoker` class handles:
- Model loading with 4-bit quantization (BitsAndBytesConfig)
- GPU validation and device management
- Thread-safe query processing
- Image and text prompt formatting for MedGemma
- Response generation with optimized temperature settings

### Backend API (`backend/main.py`)

FastAPI server providing:
- `/chat` endpoint: Accepts text prompts and optional images
- Model lifecycle management (loads on startup)
- Weights & Biases integration for logging

### Frontend (`frontend/app.py`)

Streamlit application featuring:
- Chat interface with message history
- Sidebar image upload (JPG, PNG, JPEG)
- Real-time API communication with backend
- Error handling and loading states

## Configuration

### Model Selection

To use a different MedGemma model, modify `backend/model_invoker.py`:

```python
_invoker_instance = MedGemmaInvoker(model_id="google/medgemma-2b-it")  # Example
```

### API URL

If the backend runs on a different host/port, update `frontend/app.py`:

```python
API_URL = "http://your-host:your-port/chat"
```

### Weights & Biases

The backend automatically logs to W&B. Configure your W&B credentials:
- Set `WANDB_API_KEY` environment variable
- Or login: `wandb login`

## Technical Details

- **Model**: `google/medgemma-1.5-4b-it`
- **Quantization**: 4-bit (BitsAndBytes)
- **Temperature**: 0.4 (optimized for medical accuracy)
- **Max Tokens**: 512
- **Thread Safety**: Global lock ensures single-threaded GPU access

## Troubleshooting

### GPU Not Detected

If you see "CUDA/GPU is not available":
1. Verify NVIDIA drivers are installed: `nvidia-smi`
2. Check PyTorch CUDA support: `torch.cuda.is_available()`
3. Reinstall PyTorch with correct CUDA version

### Out of Memory Errors

- The model uses 4-bit quantization, but you may need:
  - More GPU memory
  - Reduce `max_new_tokens` in `model_invoker.py`
  - Close other GPU-intensive applications

### Model Download Issues

- First run downloads ~4GB model files
- Ensure stable internet connection
- Check HuggingFace access (model may require authentication)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [MedGemma](https://huggingface.co/google/medgemma-1.5-4b-it) by Google
- Powered by [Transformers](https://huggingface.co/docs/transformers) and [FastAPI](https://fastapi.tiangolo.com/)

## Disclaimer

**⚠️ Medical Disclaimer**: This application is for informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified health providers with any questions regarding a medical condition.
