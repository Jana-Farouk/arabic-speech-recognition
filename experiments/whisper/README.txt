
JAY Arabic Speech Recognition - Whisper

Base model: openai/whisper-small
Fine-tuning method: LoRA
Training epochs: 3
Training data: 10 hours of Arabic speech
Best checkpoint: step 1722

Evaluation results:
Baseline WER: 46.92%
Fine-tuned WER: 39.36%

Baseline CER: 17.79%
Fine-tuned CER: 12.92%

Requirements:
- Install dependencies from requirements.txt.
- Install FFmpeg.
- Internet access is required for the initial base model download.
- Audio recordings must be 30 seconds or shorter.

Usage:

from whisper_inference import load_model, transcribe_audio

model, processor, device = load_model("best_adapter")

text = transcribe_audio(
    "example.wav",
    model,
    processor,
    device
)

print(text)
