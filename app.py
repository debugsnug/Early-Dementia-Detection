"""Flask inference API for Early Dementia Detection using TD-CMA."""

import io
import os
import traceback
import librosa
import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from transformers import pipeline

from src.extract_rich_features import extract_mel_segments, extract_psycholinguistic
from src.fusion_models import TemporalDiscourseCrossModalFusion
from src.linguistic_processing import text_to_tensor

FUSION_WEIGHTS = os.environ.get("FUSION_WEIGHTS", "checkpoints/td_cma_best.pt")
SCALER_STATS = os.environ.get("SCALER_STATS", "checkpoints/scaler_stats.npz")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fusion_model = TemporalDiscourseCrossModalFusion(use_gate=False).to(device)
fusion_model.load_state_dict(torch.load(FUSION_WEIGHTS, map_location=device))
fusion_model.eval()

stats = np.load(SCALER_STATS)
ps_mean = torch.from_numpy(stats["ps_mean"]).to(device)
ps_std = torch.from_numpy(stats["ps_std"]).to(device)
ls_mean = torch.from_numpy(stats["ls_mean"]).to(device)
ls_std = torch.from_numpy(stats["ls_std"]).to(device)
psy_mean = torch.from_numpy(stats["psy_mean"]).to(device)
psy_std = torch.from_numpy(stats["psy_std"]).to(device)

transcriber = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=0 if torch.cuda.is_available() else -1,
)

app = Flask(__name__)
CORS(app)


def predict_audio(audio_buffer: io.BytesIO) -> dict:
    y, sr = librosa.load(audio_buffer, sr=16000)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    prosodic_seg = torch.from_numpy(extract_mel_segments(S_db)).unsqueeze(0).to(device)
    prosodic_seg = (prosodic_seg - ps_mean) / ps_std

    transcript = transcriber(y, max_new_tokens=256, chunk_length_s=30, batch_size=4)["text"]
    ling_tensor, seq_lens = text_to_tensor(transcript, device)
    psy_tensor = torch.from_numpy(extract_psycholinguistic(transcript)).unsqueeze(0).to(device)
    psy_tensor = (psy_tensor - psy_mean) / psy_std

    with torch.no_grad():
        slen = int(seq_lens.item())
        if slen > 0:
            ling_tensor[:, :slen] = (ling_tensor[:, :slen] - ls_mean) / ls_std
        logits = fusion_model(prosodic_seg, ling_tensor, seq_lens, psy_tensor)
        risk_prob = float(torch.sigmoid(logits)[0, 0].item())

    return {"risk_probability": risk_prob, "transcript": transcript}


@app.route("/predict", methods=["POST"])
def handle_prediction():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    audio_buffer = io.BytesIO(request.files["audio"].read())
    try:
        return jsonify(predict_audio(audio_buffer))
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
