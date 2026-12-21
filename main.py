import subprocess
import tempfile
import logging
from pathlib import Path
from functools import lru_cache
from threading import Lock

import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import whisper_inference as whisper
import artst_inference as artst

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Arabic Speech Recognition")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

inference_lock = Lock()
logger = logging.getLogger(__name__)


# Load each model once and reuse it for subsequent requests.
@lru_cache(maxsize=1)
def get_whisper():
    return whisper.load_model(
        BASE_DIR / "models" / "whisper" / "best_adapter"
    )


@lru_cache(maxsize=1)
def get_artst():
    return artst.load_model(
        BASE_DIR / "models" / "artst",
        device="cpu"
    )


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/transcribe")
def transcribe(
    audio: UploadFile = File(...),
    model: str = Form(...)
):
    if model not in ["whisper", "artst", "both"]:
        raise HTTPException(400, "Invalid model selection.")

    # Limit uploaded files to 25 MB.
    data = audio.file.read(25 * 1024 * 1024 + 1)

    if not data or len(data) > 25 * 1024 * 1024:
        raise HTTPException(400, "Invalid audio file size.")

    # Temporary files are removed after processing.
    with tempfile.TemporaryDirectory() as folder:
        input_path = Path(folder) / "input_audio"
        wav_path = Path(folder) / "audio.wav"

        input_path.write_bytes(data)

        # Convert uploaded audio to mono, 16 kHz WAV.
        try:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y",
                    "-loglevel", "error",
                    "-i", str(input_path),
                    "-vn", "-ac", "1", "-ar", "16000",
                    "-t", "31", str(wav_path)
                ],
                check=True,
                capture_output=True,
                timeout=30
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise HTTPException(400, "Unable to process audio.")

        info = sf.info(wav_path)

        if info.duration <= 0 or info.duration > 30:
            raise HTTPException(400, "Audio must be between 0 and 30 seconds.")

        results = {}

        # Prevent concurrent inference from overloading memory.
        try:
            with inference_lock:
                if model in ["whisper", "both"]:
                    m, p, d = get_whisper()
                    results["whisper"] = whisper.transcribe_audio(
                        wav_path, m, p, d
                    )

                if model in ["artst", "both"]:
                    m, p = get_artst()
                    results["artst"] = artst.transcribe_audio(
                        wav_path, m, p
                    )

        except Exception:
            logger.exception("Transcription failed")
            raise HTTPException(500, "Transcription failed.")

        return {"transcriptions": results}