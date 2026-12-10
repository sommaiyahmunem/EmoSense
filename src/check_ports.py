import numpy as np
import wave

with wave.open("live_audio_continuous.wav", "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16)

print("Total samples:", len(audio))
print("Min:", audio.min(), "Max:", audio.max())
print("Mean abs value:", np.abs(audio).mean())
print("First 50 samples:", audio[:50])