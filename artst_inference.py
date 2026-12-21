
from pathlib import Path
from functools import lru_cache
from math import gcd

import torch
import numpy as np
import soundfile as sf

from scipy.signal import resample_poly
from transformers import (
    SpeechT5FeatureExtractor,
    SpeechT5Tokenizer,
    SpeechT5Processor,
    SpeechT5ForSpeechToText
)
from peft import PeftModel


@lru_cache(maxsize=2)
def load_model(model_dir=None, device="cpu"):

    root = (
        Path(model_dir)
        if model_dir is not None
        else Path(__file__).resolve().parent
    )

    tokenizer = SpeechT5Tokenizer.from_pretrained(
        root / "processor"
    )

    feature_extractor = SpeechT5FeatureExtractor.from_pretrained(
    root / "processor"
)
    
    processor = SpeechT5Processor(
    feature_extractor=feature_extractor,
    tokenizer=tokenizer
)
    

    base_model = SpeechT5ForSpeechToText.from_pretrained(
        "MBZUAI/artst_asr_v2",
        torch_dtype=torch.float32
    )

    model = PeftModel.from_pretrained(
        base_model,
        root / "adapter",
        is_trainable=False
    ).to(device)

    model.eval()

    return model, processor


@torch.inference_mode()
def transcribe_audio(audio_path, model=None, processor=None):

    if model is None and processor is None:
        model, processor = load_model()

    if model is None or processor is None:
        raise ValueError("Provide both model and processor")

    audio, sr = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True
    )

    audio = audio.mean(axis=1, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Audio file is empty")

    if sr != 16000:
        factor = gcd(sr, 16000)

        audio = resample_poly(
            audio,
            16000 // factor,
            sr // factor
        ).astype(np.float32)

    device = next(model.parameters()).device

    inputs = processor(
        audio=audio,
        sampling_rate=16000,
        return_tensors="pt"
    ).to(device)

    predicted_ids = model.generate(
        **inputs,
        max_length=250,
        num_beams=1,
        do_sample=False
    )

    return processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]
