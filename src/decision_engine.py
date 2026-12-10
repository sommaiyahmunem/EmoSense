import serial
import time
import wave
import struct
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pickle
import json
import os
import datetime
import subprocess
import csv
from scipy.signal import find_peaks
from collections import deque
from groq import Groq
import whisper as whisper_lib
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# CONFIG
# ============================================================
PORT                      = "COM3"
BAUD                      = 921600
WINDOW_SECONDS            = 35
MAX_AUDIO_LEN             = 600
INTERVENTION_COOLDOWN_SEC = 0
ACOUSTIC_WEIGHT           = 0.4
SEMANTIC_WEIGHT           = 0.6

# ============================================================
# SESSION SETUP
# ============================================================
session_id  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
session_dir = f"session_{session_id}"
os.makedirs(session_dir, exist_ok=True)
print(f"Session data saving to: {session_dir}/")

wf_session = wave.open(os.path.join(session_dir, "audio.wav"), "wb")
wf_session.setnchannels(1)
wf_session.setsampwidth(2)
wf_session.setframerate(16000)

physio_log      = open(os.path.join(session_dir, "physio_log.csv"), "w")
decision_log    = open(os.path.join(session_dir, "decision_log.csv"), "w", newline="")
decision_writer = csv.writer(decision_log)
physio_log.write("timestamp,temp,ir,accx,accy,accz\n")
decision_writer.writerow([
    "timestamp", "arousal", "valence",
    "acoustic_stress", "semantic_stress", "blended_stress",
    "top_speech", "top_physio", "transcript", "decision"
])

# ============================================================
# LOAD MODELS
# ============================================================
print("Loading models...")

with open("physiological_model_FINAL.pkl", "rb") as f:
    physio_saved = pickle.load(f)
physio_model        = physio_saved["model"]
physio_scaler       = physio_saved["scaler"]
physio_feature_cols = physio_saved["feature_columns"]
physio_labels_order = list(physio_model.classes_)

from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

speech_model_path        = "speech_model"
speech_model             = Wav2Vec2ForSequenceClassification.from_pretrained(speech_model_path)
speech_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(speech_model_path)
speech_model.eval()

with open(os.path.join(speech_model_path, "label_map.json")) as f:
    label_map = json.load(f)
id2label            = {int(k): v for k, v in label_map["id2label"].items()}
speech_labels_order = [id2label[i] for i in sorted(id2label.keys())]

print("Loading Whisper base (live transcription)...")
whisper_live = whisper_lib.load_model("base")

groq_client = Groq()

print("All models loaded.\n")

# ============================================================
# LOAD LAST SESSION STRESS TOPIC FOR PERSONALISED OLED
# ============================================================
def get_last_stress_topic():
    session_folders = sorted(
        [f for f in os.listdir(".") if f.startswith("session_") and os.path.isdir(f)],
        reverse=True
    )
    for folder in session_folders[1:]:  # skip current session
        insight_file = os.path.join(folder, "session_insight.txt")
        if os.path.exists(insight_file):
            with open(insight_file, "r") as f:
                lines = f.readlines()
            for line in lines:
                line = line.strip()
                if (line and ":" in line
                        and not line.startswith("Session")
                        and not line.startswith("STRESS")
                        and not line.startswith("CALM")
                        and not line.startswith("PERSONALIZED")):
                    topic = line.split(":")[0].strip()
                    if topic:
                        return topic
    return None

last_stress_topic = get_last_stress_topic()
if last_stress_topic:
    print(f"Last session top stress topic: '{last_stress_topic}'")
else:
    print("No previous session insight found — starting fresh.")

# ============================================================
# VAD MAPPINGS + FUSION
# ============================================================
speech_to_av = {
    "angry":     {"arousal":  0.60, "valence": -0.61},
    "disgust":   {"arousal":  0.62, "valence": -0.61},
    "fear":      {"arousal":  0.82, "valence": -0.62},
    "happy":     {"arousal":  0.51, "valence":  0.81},
    "neutral":   {"arousal":  0.00, "valence":  0.00},
    "sad":       {"arousal": -0.27, "valence": -0.64},
    "surprised": {"arousal":  0.67, "valence":  0.40},
    "calm":      {"arousal": -0.30, "valence":  0.60},
}

physio_to_stress = {
    "stress":     0.9,
    "baseline":   0.4,
    "meditation": 0.1,
}

def fuse_predictions(speech_probs, physio_probs, speech_labels, physio_labels):
    arousal      = sum(speech_probs[i] * speech_to_av[lbl]["arousal"]
                       for i, lbl in enumerate(speech_labels))
    valence      = sum(speech_probs[i] * speech_to_av[lbl]["valence"]
                       for i, lbl in enumerate(speech_labels))
    stress_score = sum(physio_probs[i] * physio_to_stress[lbl]
                       for i, lbl in enumerate(physio_labels))
    combined_arousal = 0.5 * arousal + 0.5 * stress_score
    return {
        "arousal":      round(combined_arousal, 3),
        "valence":      round(valence, 3),
        "stress_score": round(stress_score, 3),
    }

def decision_engine(fused):
    if fused["stress_score"] > 0.68:
        return "High arousal (sustained) -> guided breathing intervention"
    elif fused["arousal"] > 0.6 and fused["valence"] < -0.35 and fused["stress_score"] < 0.68:
        return "High arousal spike -> grounding prompt (3-3-3 rule)"
    elif fused["arousal"] < 0.3 and fused["valence"] < -0.3:
        return "Low arousal, negative valence -> gentle check-in prompt"
    elif fused["stress_score"] < 0.35 and fused["valence"] > 0.2:
        return "Positive/calm trend -> brief encouragement message"
    else:
        return "No intervention needed"

# ============================================================
# SEMANTIC STRESS CHECK
# ============================================================
def get_semantic_stress(transcript_text):
    """
    Fast semantic stress assessment based on CONTENT MEANING, not voice tone.
    Catches the 'calm voice, stressful topic' case that Wav2Vec2 misses.
    Returns (score, reason) or (None, '') if call fails.
    """
    if not transcript_text or len(transcript_text.strip()) < 5:
        return None, ""

    prompt = f"""
Rate the stress level of this spoken text based on its CONTENT AND MEANING only.
Ignore how it sounds — someone can speak calmly about very stressful things.

Text: "{transcript_text}"

Return ONLY a JSON object, nothing else:
{{
  "semantic_stress": 0.0,
  "reason": "one short phrase explaining why"
}}

semantic_stress scale:
  0.0 = completely calm, positive, or neutral content
  0.5 = mildly stressful content
  1.0 = highly stressful content (deadlines, conflict, fear, overwhelm)
"""
    try:
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="openai/gpt-oss-20b",
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        return float(result.get("semantic_stress", 0.0)), result.get("reason", "")
    except Exception as e:
        print(f"  [Semantic check failed: {e}]")
        return None, ""

# ============================================================
# PHYSIOLOGICAL FEATURE EXTRACTION
# ============================================================
def compute_heart_rate(ir_values, sample_rate_hz):
    ir_arr = np.array(ir_values)
    if len(ir_arr) < 10:
        return np.nan, np.nan
    peaks, _ = find_peaks(ir_arr, distance=sample_rate_hz * 0.4)
    if len(peaks) < 2:
        return np.nan, np.nan
    ibi_sec = np.diff(peaks) / sample_rate_hz
    hr_bpm  = 60 / ibi_sec
    return np.mean(hr_bpm), np.std(hr_bpm)

def compute_physio_features(window):
    if len(window) < 10:
        return None
    temps   = np.array([w[1] for w in window])
    irs     = np.array([w[2] for w in window])
    accx    = np.array([w[3] for w in window])
    accy    = np.array([w[4] for w in window])
    accz    = np.array([w[5] for w in window])
    acc_mag = np.sqrt(accx**2 + accy**2 + accz**2)
    ts      = np.array([w[0] for w in window])
    dur_s   = (ts[-1] - ts[0]) / 1000.0
    sr      = len(window) / dur_s if dur_s > 0 else 40
    hr_mean, hr_std = compute_heart_rate(irs, sr)
    return {
        "bvp_mean":   np.mean(irs),    "bvp_std":  np.std(irs),
        "bvp_min":    np.min(irs),     "bvp_max":  np.max(irs),
        "hr_mean":    hr_mean,          "hr_std":   hr_std,
        "temp_mean":  np.mean(temps),   "temp_std": np.std(temps),
        "temp_min":   np.min(temps),    "temp_max": np.max(temps),
        "temp_slope": (temps[-1] - temps[0]) / dur_s if dur_s > 0 else 0,
        "acc_mean":   np.mean(acc_mag), "acc_std":  np.std(acc_mag),
        "acc_max":    np.max(acc_mag),
    }

def get_physio_probs(feature_row):
    missing = [c for c in physio_feature_cols if c not in feature_row]
    if missing:
        return None
    X        = pd.DataFrame([feature_row])[physio_feature_cols]
    X_scaled = physio_scaler.transform(X)
    return physio_model.predict_proba(X_scaled)[0]

def get_speech_probs(audio_samples, sample_rate=16000):
    audio_np = np.array(audio_samples, dtype=np.float32) / 32768.0
    inputs   = speech_feature_extractor(
        audio_np, sampling_rate=sample_rate, return_tensors="pt", padding=True
    )
    with torch.no_grad():
        outputs = speech_model(**inputs)
        probs   = F.softmax(outputs.logits, dim=1).numpy()[0]
    return probs

# ============================================================
# SERIAL HELPERS
# ============================================================
def read_exact(ser, n, timeout_s=1.0):
    buf   = bytearray()
    start = time.time()
    while len(buf) < n:
        if time.time() - start > timeout_s:
            return None
        chunk = ser.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
    return bytes(buf)

def find_sync_only(ser):
    """Only returns True once the exact 2-byte sync marker is found.
    Nothing else counts as a signal anymore — removes false positives
    from stray audio bytes coincidentally matching control characters."""
    start = time.time()
    prev  = None
    while time.time() - start < 2.0:
        b = ser.read(1)
        if not b:
            continue
        if prev == b'\xAA' and b == b'\x55':
            return True
        prev = b
    return False

def decision_to_command(decision_text):
    if "guided breathing" in decision_text:
        return b'B'
    elif "grounding prompt" in decision_text:
        return b'G'
    elif "check-in" in decision_text:
        return b'C'
    elif "encouragement" in decision_text:
        return b'E'
    else:
        return b'N'

# ============================================================
# CONNECT
# ============================================================
ser = serial.Serial(PORT, BAUD, timeout=0.05)
try:
    ser.set_buffer_size(rx_size=65536, tx_size=65536)
except AttributeError:
    pass
time.sleep(2)
print("Connected. Starting live session...\n")

if last_stress_topic:
    topic_bytes = last_stress_topic[:20].encode("utf-8")
    ser.write(b'T')
    ser.write(bytes([len(topic_bytes)]))
    ser.write(topic_bytes)
    time.sleep(0.1)
    print(f"Sent stress context '{last_stress_topic}' to device.\n")

# ============================================================
# RUNTIME STATE
# ============================================================
physio_window          = deque()
audio_window           = deque()
last_decision_time     = time.time()
last_intervention_time = 0
intervention_active    = False

# ============================================================
# MAIN LOOP
# ============================================================
try:
    while True:
        if intervention_active:
            last_decision_time = time.time()
            # still require sync-protection for the END signal
            if find_sync_only(ser):
                header = ser.read(1)
                if header == b']':
                    print("\n>>> Intervention completed. Resuming live tracking. <<<\n")
                    intervention_active = False
                    last_decision_time  = time.time()
                    physio_window.clear()
                    audio_window.clear()
                # anything else received while intervention is active gets ignored/discarded
            continue

        if not find_sync_only(ser):
            continue

        header = ser.read(1)
        if not header:
            continue

        if header == b'[':
            print("\n>>> Hardware started intervention. Freezing decision layer. <<<")
            intervention_active = True
            physio_window.clear()
            audio_window.clear()
            last_decision_time = time.time()
            continue

        elif header == b']':
            # stray end without a start — ignore, don't print anything misleading
            continue

        elif header == b'P':
            payload = read_exact(ser, 24, timeout_s=0.5)
            if payload is None:
                continue
            ts, temp, ir, accx, accy, accz = struct.unpack('<Ifffff', payload)
            physio_log.write(f"{ts},{temp},{ir},{accx},{accy},{accz}\n")
            physio_log.flush()
            physio_window.append((ts, temp, ir, accx, accy, accz))
            cutoff = ts - (WINDOW_SECONDS * 1000)
            while physio_window and physio_window[0][0] < cutoff:
                physio_window.popleft()

        elif header == b'A':
            lenbytes = read_exact(ser, 2, timeout_s=0.5)
            if lenbytes is None:
                continue
            (length,) = struct.unpack('<H', lenbytes)
            if length == 0 or length > MAX_AUDIO_LEN:
                continue
            audio_data = read_exact(ser, length, timeout_s=0.5)
            if audio_data is None or len(audio_data) < length:
                continue
            wf_session.writeframes(audio_data)
            samples = struct.unpack(f'<{len(audio_data)//2}h', audio_data)
            audio_window.extend(samples)
            max_audio_samples = WINDOW_SECONDS * 16000
            while len(audio_window) > max_audio_samples:
                audio_window.popleft()

        # ---- DECISION CYCLE ----
        if time.time() - last_decision_time >= WINDOW_SECONDS:
            last_decision_time = time.time()

            physio_feats = compute_physio_features(list(physio_window))
            if physio_feats is None or len(audio_window) < 16000:
                print("Collecting data... not enough yet.")
                continue

            physio_probs = get_physio_probs(physio_feats)
            speech_probs = get_speech_probs(list(audio_window))
            if physio_probs is None:
                print("Physio feature mismatch, skipping.")
                continue

            # acoustic fusion
            result          = fuse_predictions(speech_probs, physio_probs,
                                                speech_labels_order, physio_labels_order)
            top_speech      = speech_labels_order[np.argmax(speech_probs)]
            top_physio      = physio_labels_order[np.argmax(physio_probs)]
            acoustic_stress = result["stress_score"]

            # live transcription (Whisper tiny)
            audio_np   = np.array(list(audio_window), dtype=np.float32) / 32768.0
            w_result   = whisper_live.transcribe(audio_np, fp16=False, language="en")
            transcript = w_result["text"].strip()

            # semantic stress check (Groq)
            semantic_stress, semantic_reason = get_semantic_stress(transcript)
            if semantic_stress is not None:
                blended_stress = (ACOUSTIC_WEIGHT * acoustic_stress +
                                  SEMANTIC_WEIGHT * semantic_stress)
                disagreement = abs(acoustic_stress - semantic_stress) > 0.3
            else:
                blended_stress = acoustic_stress
                disagreement   = False

            # update result with blended stress before decision
            result["stress_score"] = round(blended_stress, 3)
            decision = decision_engine(result)

            # log
            decision_writer.writerow([
                time.strftime('%H:%M:%S'),
                result['arousal'], result['valence'],
                round(acoustic_stress, 3),
                round(semantic_stress, 3) if semantic_stress is not None else "",
                round(blended_stress, 3),
                top_speech, top_physio,
                transcript[:100], decision
            ])
            decision_log.flush()

            # print live summary
            print(f"\n{'='*60}")
            print(f"Live Decision @ {time.strftime('%H:%M:%S')}")
            print(f"  Transcript   : '{transcript[:55]}'" +
                  ("..." if len(transcript) > 55 else ""))
            print(f"  Speech (acou): {top_speech} ({speech_probs.max():.2f})")
            print(f"  Physio       : {top_physio} ({physio_probs.max():.2f})")
            print(f"  Stress acou  : {acoustic_stress:.3f}")
            if semantic_stress is not None:
                print(f"  Stress seman : {semantic_stress:.3f}  ({semantic_reason})")
                print(f"  Stress blend : {blended_stress:.3f}  "
                      f"[{int(ACOUSTIC_WEIGHT*100)}% acou + "
                      f"{int(SEMANTIC_WEIGHT*100)}% seman]")
            if disagreement:
                print(f"  [!] Acoustic/semantic disagreement — semantic overriding")
            print(f"  Arousal      : {result['arousal']:.3f}  "
                  f"Valence: {result['valence']:.3f}")
            print(f"  Decision     : {decision}")
            print(f"{'='*60}")

            # send command with cooldown
            now = time.time()
            if decision != "No intervention needed":
                if now - last_intervention_time >= INTERVENTION_COOLDOWN_SEC:
                    last_intervention_time = now
                    ser.write(decision_to_command(decision))
                else:
                    remaining = int(INTERVENTION_COOLDOWN_SEC -
                                    (now - last_intervention_time))
                    print(f"  [Cooldown: {remaining}s before next intervention]")
                    ser.write(b'N')
            else:
                ser.write(b'N')
            ser.reset_input_buffer() 

except KeyboardInterrupt:
    print("\nSession ended.")

finally:
    wf_session.close()
    physio_log.close()
    decision_log.close()
    ser.write(b'S')   # tell ESP32 to stop streaming and show "thinking" state
    time.sleep(0.1)
    ser.close()
    print(f"All files saved to: {session_dir}/")
    print("\nStarting automatic session analysis...")
    subprocess.run(["python", os.path.join(os.path.dirname(os.path.abspath(__file__)), "relationship_llm.py"), session_dir])