
import subprocess
import tempfile

from pathlib import Path
from contextlib import nullcontext

import torch
import soundfile as sf

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)

from peft import PeftModel


def load_model(adapter_dir):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    processor = WhisperProcessor.from_pretrained(
        adapter_dir,
        language="Arabic",
        task="transcribe"
    )

    base_model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-small"
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir
    ).to(device)

    model.eval()

    return model, processor, device


def transcribe_audio(audio_path, model, processor, device):

    # Convert input audio to mono 16 kHz WAV
    with tempfile.TemporaryDirectory() as temp_dir:

        wav_path = Path(temp_dir) / "audio.wav"

        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel", "error",
                "-i", str(audio_path),
                "-ac", "1",
                "-ar", "16000",
                str(wav_path)
            ],
            check=True,
            capture_output=True
        )

        audio, sr = sf.read(
            wav_path,
            dtype="float32"
        )

    if len(audio) == 0:
        raise ValueError("Empty audio recording.")

    if len(audio) / sr > 30:
        raise ValueError("Please upload audio up to 30 seconds.")

    features = processor.feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
        do_normalize=True
    )

    device = torch.device(device)

    precision_context = (
        torch.autocast("cuda", dtype=torch.float16)
        if device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode():

        with precision_context:

            predicted_ids = model.generate(
                input_features=features.input_features.to(device),
                attention_mask=features.attention_mask.to(device),
                language="ar",
                task="transcribe",
                max_new_tokens=256,
                num_beams=1,
                do_sample=False,
                use_cache=True
            )

    return processor.tokenizer.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0].strip()
