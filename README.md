# Arabic Speech Recognition

An Arabic Automatic Speech Recognition (ASR) system that converts spoken Arabic into written text using two fine-tuned deep learning models: Whisper and ArTST.

The application provides an interactive web interface where users can upload audio recordings or record their voices, select a recognition model, and compare transcription results.

## Features

- Arabic speech-to-text transcription.
- Two fine-tuned ASR models: Whisper and ArTST.
- Individual model selection or side-by-side comparison.
- Audio file uploading and playback.
- Microphone recording.
- Arabic transcription display with right-to-left text formatting.
- Copyable transcription results.
- REST API for audio transcription.
- Cloud deployment using Docker and Microsoft Azure.

## Models

The system integrates two fine-tuned pretrained models.

| Model | Base Model | Fine-tuning Method |
|---|---|---|
| Whisper | `openai/whisper-small` | LoRA |
| ArTST | `MBZUAI/artst_asr_v2` | LoRA |

### Evaluation Results

The following results were obtained during model evaluation:

| Model | Word Error Rate (WER) | Character Error Rate (CER) |
|---|---:|---:|
| Whisper | 39.36% | 12.92% |
| ArTST | 29.90% | 10.95% |

Lower WER and CER values indicate better transcription performance.

## Technologies Used

- Python 3.12.10
- PyTorch
- Hugging Face Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- FastAPI
- Uvicorn
- HTML, CSS and JavaScript
- FFmpeg
- Docker
- Microsoft Azure Container Apps

## Project Structure

```text
speech_recognition/
│
├── main.py
├── whisper_inference.py
├── artst_inference.py
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
│   ├── whisper/
│   │   └── best_adapter/
│   │
│   └── artst/
│       └── ...
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

The model directories contain the fine-tuned adapters and their required configuration and processor files.

## Installation and Setup

### 1. Requirements

Make sure the following are installed:

- Python 3.12.10
- FFmpeg
- Git (optional)
- Docker (for containerized deployment)

FFmpeg must be installed and accessible through the system PATH.

### 2. Clone the Repository

```bash
git clone <repository-url>
cd speech_recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

Start the FastAPI server:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the application in your browser:

http://127.0.0.1:8000

The pretrained base models are loaded when needed. An internet connection may be required for their initial download from Hugging Face.

## Using the Application

1. Open the web application.
2. Upload an audio file or record audio using the microphone.
3. Preview the selected recording if needed.
4. Select one of the available recognition options:
   - Whisper
   - ArTST
   - Compare both models
5. Click **Transcribe Audio**.
6. View the generated Arabic transcription.
7. Copy the transcription using the Copy button.

## API Documentation

The backend provides a REST API through FastAPI.

### Transcription Endpoint

**Endpoint:**

```http
POST /api/transcribe
```

**Request type:** `multipart/form-data`

| Parameter | Type | Description |
|---|---|---|
| audio | File | Input audio recording |
| model | String | `whisper`, `artst`, or `both` |

**Example using cURL:**

```bash
curl -X POST \
  http://127.0.0.1:8000/api/transcribe \
  -H "accept: application/json" \
  -F "audio=@sample.wav" \
  -F "model=both"
```

**Example response:**

```json
{
  "transcriptions": {
    "whisper": "Arabic transcription from Whisper",
    "artst": "Arabic transcription from ArTST"
  }
}
```

When a single model is selected, the response contains only that model's transcription.

### Audio Processing

Before transcription, uploaded audio is processed using FFmpeg.

The backend:
- Converts audio to mono.
- Resamples it to 16 kHz.
- Accepts recordings between 0 and 30 seconds.
- Enforces a maximum upload size of 25 MB.
- Uses temporary files that are removed after processing.

### API Documentation Interface

FastAPI automatically provides interactive API documentation at:

http://127.0.0.1:8000/docs

## Docker Deployment

The application can be packaged and executed using Docker.

### Build the Image

```bash
docker build -t speech-arabic-asr .
```

### Run the Container

```bash
docker run --rm -p 8000:8000 speech-arabic-asr
```

The application will be available at:

http://127.0.0.1:8000

## Cloud Deployment

The application is deployed using **Microsoft Azure Container Apps**.

- Containerization: Docker
- Hosting platform: Azure Container Apps
- Workload profile: Consumption
- Operating mode: CPU inference
- Public access: HTTPS

**Live Application:**

https://speech-arabic-asr.thankfulmeadow-a1ed6776.francecentral.azurecontainerapps.io

The deployment supports online access to the application without requiring users to run the backend locally.

## Limitations

- Transcription accuracy depends on audio quality, dialect, pronunciation and background noise.
- Audio duration is limited to 30 seconds per request.
- The application uses CPU-based inference, which may result in longer processing times.
- Initial model loading can take additional time because pretrained model weights may need to be downloaded.
- The first request after a period of inactivity may take longer due to automatic scaling.

## Conclusion

This project presents an Arabic speech recognition application integrating two fine-tuned models, Whisper and ArTST. It combines model inference, audio processing, a web-based interface and cloud deployment into a single application, allowing users to generate and compare Arabic speech transcriptions.