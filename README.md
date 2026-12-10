![Python](https://img.shields.io/badge/python-3.x-blue) 
![ESP32](https://img.shields.io/badge/hardware-ESP32-red)
# EmoSense

A real-time, multimodal wearable prototype that detects stress from **speech**, **physiological signals** and **what the person is talking about**, then responds with a personalized intervention on a small OLED screen: guided breathing, a grounding prompt, a check-in or encouragement.

Built during a 5-week Physical AI internship at **Pi Lab, FAST-NUCES Islamabad** (July to August 2026).

> **Note:** EmoSense is a student research prototype. It is not a medical device and must not be used for diagnosis or treatment.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Results](#results)
- [Hardware](#hardware)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Serial Protocol](#serial-protocol)
- [Challenges and Lessons](#challenges-and-lessons)
- [Limitations and Future Work](#limitations-and-future-work)
- [Acknowledgements](#acknowledgements)
- [References](#references)

---

## Overview

Stress is often noticed too late. EmoSense senses a person passively, with no constant self-logging, and combines three independent signals:

| Signal | What it captures | Component |
|---|---|---|
| **Speech tone** | How the person sounds | Fine-tuned Wav2Vec2-base emotion model |
| **Physiology** | How the body responds | Random Forest on temperature, pulse and motion features |
| **Semantics** | What the person is saying | Whisper transcription plus an LLM stress assessment |

These are fused into arousal, valence and stress scores. A rule-based decision engine then picks an intervention, which is displayed on the device with OLED animations and RGB LED feedback. After each session, an LLM builds a stress-annotated relationship graph of the topics, people and tasks discussed.

---

## How It Works

```
 INMP441 mic ──┐
 MAX30102      ├─> ESP32 ──USB serial (921600 baud)──> Laptop
 MLX90614      │      ^                                   │
 MPU9250     ──┘      │                       35-second decision window
                      │                                   │
                      │      ┌────────────────────────────┼───────────────────────┐
                      │      v                            v                       v
                      │  Wav2Vec2                 Physiological RF         Whisper -> LLM
                      │  (speech emotion)         (stress state)           (semantic stress)
                      │      └──────────────┬─────────────┘                       │
                      │             Late fusion                                   │
                      │      (arousal, valence, stress)  <── 0.4 acoustic + 0.6 semantic
                      │                     │
                      └──── command ── Decision engine
                         (OLED + LED intervention)
```

### 1. Speech emotion recognition
`facebook/wav2vec2-base` was fine-tuned on **RAVDESS** for 8 emotion classes (neutral, calm, happy, sad, angry, fear, disgust, surprised), with a frozen feature encoder and class-weighted cross-entropy loss. Audio is 16 kHz mono.

### 2. Physiological stress classification
Continuous wrist recordings from **WESAD** were turned into windows (60 seconds, 50% overlap, labeled by majority vote with a purity threshold to drop ambiguous transitions). Thirteen features per window come from BVP, temperature and acceleration: BVP statistics, heart rate mean and standard deviation (from peak detection), temperature statistics and slope, and acceleration statistics. A **Random Forest** (200 trees, balanced class weights) classifies each window as **baseline, meditation or stress**.

### 3. Late fusion
Each model's full probability distribution is used, not only its top prediction, so uncertainty is preserved:

- Speech probabilities are mapped to **arousal and valence** using values from the three-factor emotion model of Russell and Mehrabian (1977), as probability-weighted expected values.
- Physiological probabilities are mapped to a **stress score** (stress 0.9, baseline 0.4, meditation 0.1), also as an expected value.
- Final arousal = 0.5 x speech arousal + 0.5 x physiological stress score.

### 4. Semantic layer
Every 35-second window, Whisper transcribes the speech and an LLM (`gpt-oss-20b` through the Groq API) rates the stress of the **content** from 0 to 1. This catches the "calm voice, stressful topic" case that acoustic models miss. The blended stress is `0.4 x acoustic + 0.6 x semantic`.

### 5. Decision engine

| Condition | Intervention |
|---|---|
| Blended stress > 0.68 | Guided breathing (4-2-6 pattern) |
| Arousal > 0.6, valence < -0.35, stress <= 0.68 | Grounding prompt (3-3-3 rule) |
| Arousal < 0.3, valence < -0.3 | Gentle check-in |
| Stress < 0.35, valence > 0.2 | Brief encouragement |
| Otherwise | No intervention |

### 6. Session analysis and memory
When a session ends, `src/relationship_llm.py` runs automatically. It re-transcribes the full audio with Whisper, uses the LLM to extract entities, relationships and stress-relevant content, and builds a **NetworkX graph** (green for low stress, red for high) showing which topics, people or tasks were most associated with stress. It also writes a personalized insight shown in pages on the OLED. The top stress topic from the previous session is sent to the device at the start of the next one, so the breathing screen can say what it noticed last time.

---

## Results

| Component | Dataset | Result |
|---|---|---|
| Speech emotion, Wav2Vec2-base fine-tuned | RAVDESS (8 classes) | **74.7%** accuracy (best checkpoint, epoch 7) |
| Physiological stress, Random Forest (3 classes) | WESAD | **73.5%** accuracy |

**Evaluation setup**
- **Speech model:** an **actor-based** split (GroupShuffleSplit, 20% of actors held out), so the test speakers never appear in training.
- **Physiological model:** a **subject-based** split (GroupShuffleSplit, 25% of subjects held out), so the test people never appear in training.

**Model iterations**
- **Speech:** an earlier openSMILE (eGeMAPSv02, 88 features) approach with classical classifiers reached only about 0.22 (English-only) and 0.35 to 0.37 (English and Urdu) when tested on Urdu speakers. Model comparison, hyperparameter tuning and speaker normalization did not move it, so it was replaced by fine-tuned Wav2Vec2. The notebook is kept in [`experiments/`](experiments/).
- **Physiology:** the first 4-class model (baseline, stress, amusement, meditation) reached 0.658. Dropping amusement, which was hard to separate and hurt the baseline/meditation boundary, raised accuracy to 0.735.

---

## Hardware

| Component | Purpose |
|---|---|
| ESP32 | Main controller, sensing, streaming and display |
| MLX90614 | Infrared temperature |
| MAX30102 | Pulse (IR signal, used for heart rate) |
| MPU9250 | Accelerometer |
| INMP441 | I2S digital microphone (16 kHz) |
| SSD1306 OLED (128x64) | Animations, prompts and personalized insights |
| RGB LED (common anode) | Feedback matching each intervention |

**Wiring diagram**

![EmoSense wiring diagram](images/wiring.svg)

**Pin map**

| Function | Pins |
|---|---|
| I2C bus 1 (MLX90614 + OLED, 100 kHz) | SDA 21, SCL 22 |
| I2C bus 2 (MAX30102 + MPU9250, 400 kHz) | SDA 18, SCL 19 |
| I2S microphone | WS 25, SD 33, SCK 32 |
| RGB LED | R 4, G 14, B 12 |

Physiological samples are read every 25 ms. Firmware is C++ (Arduino framework).

---

## Repository Structure

```
EmoSense/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .env.example
├── images/
│   ├── wiring.svg                          wiring diagram
│   └── wiring.png
├── firmware/
│   └── wiring/
│       └── wiring.ino                      ESP32 firmware
├── src/
│   ├── decision_engine.py                  live session: reads the stream, runs models, fuses, decides
│   ├── relationship_llm.py                 post-session analysis: transcript, LLM, relationship graph, insight
│   ├── pipeline.py                         serial capture test: logs raw audio and physio to files
│   └── check_ports.py                      checks a captured audio file
├── notebooks/
│   ├── 01_speech_emotion_wav2vec2.ipynb    Wav2Vec2 fine-tuning on RAVDESS
│   ├── 02_physiological_model.ipynb        WESAD windowing and Random Forest training
│   ├── 03_late_fusion.ipynb                fusion and decision engine prototyping
│   └── colab_test.ipynb                    Colab setup and testing
└── experiments/
    ├── speech_emotion_opensmile.ipynb      earlier openSMILE + classical models (cross-lingual)
    └── relationship_extraction_spacy.py    earlier spaCy-based relationship experiment
```

---

## Getting Started

### Prerequisites
- Python 3.x
- Arduino IDE or PlatformIO with ESP32 board support
- The hardware above (the notebooks can be run without it)
- A [Groq](https://console.groq.com/) API key

### Firmware
Install these Arduino libraries: `Adafruit MLX90614`, `SparkFun MAX3010x` (provides `MAX30105.h`), `MPU9250_asukiaaa`, `Adafruit GFX` and `Adafruit SSD1306`. Flash `firmware/wiring/wiring.ino` to the ESP32. The serial monitor prints `READY` when all sensors are found.

### Python environment
```bash
git clone https://github.com/sommaiyahmunem/EmoSense.git
cd EmoSense
pip install -r requirements.txt
```
Whisper also needs `ffmpeg` installed on your system. The files in `experiments/` need extra packages: `opensmile` for the openSMILE notebook, and `spacy` and `sounddevice` for the spaCy script.

### Models
The trained models are **not stored in this repository**. Train them with the notebooks and place them in the project root:

1. Run `notebooks/01_speech_emotion_wav2vec2.ipynb` to produce the `speech_model/` folder (model, feature extractor and `label_map.json`).
2. Run `notebooks/02_physiological_model.ipynb` to produce `physiological_model_FINAL.pkl`.

### Datasets
Not included. Download them from their sources and follow their terms of use: **RAVDESS**, **WESAD** and **UrduSER** (used in the discarded multilingual experiment).

### Configuration
Copy `.env.example` to `.env` in the project root and add your key (never commit `.env`):
```
GROQ_API_KEY=your_key_here
```
Set the serial port in `src/decision_engine.py` (`PORT = "COM3"`, `BAUD = 921600`) to match your device.

### Run a live session
Run from the project root, so the model files are found:
```bash
python src/decision_engine.py
```
Press `Ctrl+C` to end the session. Audio, physiological data and the decision log are saved to a `session_<timestamp>/` folder, and `src/relationship_llm.py` then runs automatically to produce the transcript, relationship graph and personalized insight. To analyze an older session, run `python src/relationship_llm.py session_<timestamp>`.

---

## Serial Protocol

All device-to-laptop packets start with a 2-byte sync marker `0xAA 0x55`, so stray bytes in the continuous audio stream can't be mistaken for control signals.

| Header | Direction | Payload |
|---|---|---|
| `P` | ESP32 to laptop | 24 bytes: timestamp, temperature, IR, accelerometer X, Y, Z |
| `A` | ESP32 to laptop | 2-byte length, then 16-bit PCM audio (16 kHz mono) |
| `[` / `]` | ESP32 to laptop | Intervention started / finished |
| `B` `G` `C` `E` `N` | Laptop to ESP32 | Breathing, grounding, check-in, encouragement, none |
| `T` | Laptop to ESP32 | Stress topic from the previous session |
| `M` | Laptop to ESP32 | Personalized insight message (paginated on the OLED) |
| `S` | Laptop to ESP32 | Stop streaming and show the "thinking" state |

---

## Challenges and Lessons

- **Pretrained models beat hand-crafted features.** Hand-crafted openSMILE features plateaued around 0.35 to 0.37, while fine-tuned Wav2Vec2 reached 0.747.
- **I2C bus contention.** Sensors with different timing needs produced invalid readings on one shared bus. This was fixed with protocol-level changes and a redesign onto two independent I2C buses.
- **Control bytes inside the audio stream.** Unprotected single-byte control signals sent along the continuous audio stream were misread, causing random false interventions. Sync-marker-protected packets fixed it.
- **Current limits.** A vibration motor connected directly to the ESP32 exceeded its current limit and damaged the board, so that feature was dropped.
- **Embedded constraints.** Serial bandwidth and buffer behavior shaped decisions that the purely software phases never faced.
- **Scope under a fixed timeline.** Multilingual support and audio and vibration outputs were dropped to finish a working system in five weeks.

---

## Limitations and Future Work

- Fusion and blending weights (0.5/0.5 and 0.4/0.6) and the decision thresholds are **reasonable defaults, not validated** against real paired multimodal data.
- The speech model is trained on **acted** emotion (RAVDESS), which may differ from natural speech.
- The physiological model is trained on WESAD wrist recordings, while the live device uses different sensors, so it has **not been validated on the prototype's own signals**.
- Heart rate is estimated from the IR channel by peak detection, which is sensitive to motion.
- Only a limited set of states has interventions (for example, low-arousal negative states get a single check-in).
- Planned: multilingual support (Urdu), audio and vibration outputs, validation on real paired data, and graphs accumulated across many sessions to learn recurring stress topics.

---

## Acknowledgements

Built at **Pi Lab, FAST-NUCES Islamabad**, under the supervision of Ms. Mariam Bint Imran and Mr. Ali Hamza.

---

## References

1. P. Schmidt, A. Reiss, R. Duerichen, C. Marberger and K. Van Laerhoven, "Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection," ICMI '18, 2018. https://doi.org/10.1145/3242969.3242985
2. S. R. Livingstone and F. A. Russo, "RAVDESS Emotional speech audio" (dataset), 2019. https://doi.org/10.34740/KAGGLE/DSV/256618
3. M. Z. Akhtar et al., "UrduSER: A comprehensive dataset for speech emotion recognition in Urdu language," Data in Brief, vol. 60, 2025. https://doi.org/10.1016/j.dib.2025.111627
4. J. A. Russell and A. Mehrabian, "Evidence for a three-factor theory of emotions," Journal of Research in Personality, vol. 11, no. 3, 1977. https://doi.org/10.1016/0092-6566(77)90037-X
5. S. Latif, A. Qayyum, M. Usman and J. Qadir, "Cross Lingual Speech Emotion Recognition: Urdu vs. Western Languages." https://arxiv.org/abs/1812.10411

## Author

**Sommaiyah Munem**, BS Artificial Intelligence, FAST-NUCES Islamabad

## License

All rights reserved
