
// Interface elements
const audioFile = document.getElementById("audioFile");
const fileName = document.getElementById("fileName");
const audioPreview = document.getElementById("audioPreview");
const recordBtn = document.getElementById("recordBtn");
const stopBtn = document.getElementById("stopBtn");
const transcribeBtn = document.getElementById("transcribeBtn");
const model = document.getElementById("model");
const status = document.getElementById("status");

const whisperText = document.getElementById("whisperText");
const artstText = document.getElementById("artstText");
const whisperCard = document.getElementById("whisperCard");
const artstCard = document.getElementById("artstCard");

let selectedAudio = null;
let mediaRecorder;
let audioChunks = [];
let previewUrl;

// Display the selected audio
function showAudio(file) {
    selectedAudio = file;
    fileName.textContent = file.name;

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    previewUrl = URL.createObjectURL(file);
    audioPreview.src = previewUrl;
    audioPreview.hidden = false;

    whisperText.textContent = "";
    artstText.textContent = "";
    status.textContent = "";
}

// Upload an audio file
audioFile.addEventListener("change", () => {
    if (audioFile.files.length > 0) {
        showAudio(audioFile.files[0]);
    }
});

// Record audio using the microphone
recordBtn.addEventListener("click", async () => {
    let stream;

    try {
        stream = await navigator.mediaDevices.getUserMedia({
            audio: true
        });

        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = () => {
            const type = mediaRecorder.mimeType;
            const extension = type.includes("mp4") ? "mp4"
                : type.includes("ogg") ? "ogg" : "webm";

            const recording = new File(
                audioChunks,
                `recording.${extension}`,
                { type: type }
            );

            stream.getTracks().forEach(track => track.stop());

            audioFile.value = "";
            showAudio(recording);

            recordBtn.disabled = false;
            stopBtn.disabled = true;
            transcribeBtn.disabled = false;
            audioFile.disabled = false;

            status.textContent = "Recording ready.";
        };

        mediaRecorder.start();

        recordBtn.disabled = true;
        stopBtn.disabled = false;
        transcribeBtn.disabled = true;
        audioFile.disabled = true;

        status.textContent = "Recording...";

    } catch (error) {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }

        status.textContent = "Could not access the microphone.";
    }
});

stopBtn.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
    }
});

// Show results for the selected model
function updateCards() {
    whisperCard.hidden = model.value === "artst";
    artstCard.hidden = model.value === "whisper";
}

model.addEventListener("change", updateCards);
updateCards();

// Send audio to the transcription API
transcribeBtn.addEventListener("click", async () => {
    if (!selectedAudio) {
        status.textContent = "Please upload or record audio first.";
        return;
    }

    const formData = new FormData();
    formData.append("audio", selectedAudio);
    formData.append("model", model.value);

    transcribeBtn.disabled = true;
    recordBtn.disabled = true;
    audioFile.disabled = true;
    model.disabled = true;

    whisperText.textContent = "";
    artstText.textContent = "";

    status.textContent = "Transcribing audio. Please wait...";
    transcribeBtn.textContent = "Transcribing...";

    try {
        const response = await fetch("/api/transcribe", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error("Transcription failed.");
        }

        const data = await response.json();

        whisperText.textContent =
            data.transcriptions.whisper ?? "";

        artstText.textContent =
            data.transcriptions.artst ?? "";

        status.textContent = "Transcription completed.";

    } catch (error) {
        status.textContent =
            "Transcription failed. Please try again.";

        console.error(error);

    } finally {
        transcribeBtn.disabled = false;
        recordBtn.disabled = false;
        audioFile.disabled = false;
        model.disabled = false;

        transcribeBtn.textContent = "Transcribe audio";
    }
});

// Copy transcription to the clipboard
document.querySelectorAll(".copy-btn").forEach(button => {
    button.addEventListener("click", async () => {
        const text = document.getElementById(
            button.dataset.target
        ).textContent;

        if (!text.trim()) {
            return;
        }

        try {
            await navigator.clipboard.writeText(text);

            button.textContent = "Copied!";

            setTimeout(() => {
                button.textContent = "Copy";
            }, 1500);

        } catch (error) {
            status.textContent = "Could not copy the text.";
        }
    });
});
