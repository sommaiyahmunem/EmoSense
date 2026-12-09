import serial
import time
import wave
import struct

PORT = "COM3"
BAUD = 921600

ser = serial.Serial(PORT, BAUD, timeout=2)
try:
    ser.set_buffer_size(rx_size=65536, tx_size=65536)
except AttributeError:
    pass

time.sleep(2)
print("Listening on port:", PORT)

wf = wave.open("live_audio_continuous.wav", "wb")
wf.setnchannels(1)
wf.setsampwidth(2)
wf.setframerate(16000)

physio_log = open("live_physio_log.csv", "w")
physio_log.write("timestamp,temp,ir,accx,accy,accz\n")

MAX_AUDIO_LEN = 600

def read_exact(ser, n, timeout_s=1.0):
    buf = bytearray()
    start = time.time()
    while len(buf) < n:
        if time.time() - start > timeout_s:
            return None
        chunk = ser.read(n - len(buf))
        if not chunk:
            continue
        buf.extend(chunk)
    return bytes(buf)

def find_sync(ser, timeout_s=2.0):
    start = time.time()
    prev = None
    while time.time() - start < timeout_s:
        b = ser.read(1)
        if not b:
            continue
        if prev == b'\xAA' and b == b'\x55':
            return True
        prev = b
    return False

desync_count = 0
packet_count = 0
print_counter = 0

try:
    while True:
        if not find_sync(ser):
            desync_count += 1
            continue

        header = ser.read(1)
        if not header:
            desync_count += 1
            continue

        if header == b'P':
            payload = read_exact(ser, 24, timeout_s=0.5)
            if payload is None:
                desync_count += 1
                continue
            ts, temp, ir, accx, accy, accz = struct.unpack('<Ifffff', payload)
            physio_log.write(f"{ts},{temp},{ir},{accx},{accy},{accz}\n")
            packet_count += 1
            print_counter += 1
            if print_counter % 20 == 0:
                print(f"PHYSIO: temp={temp:.2f} ir={ir:.0f}")

        elif header == b'A':
            lenbytes = read_exact(ser, 2, timeout_s=0.5)
            if lenbytes is None:
                desync_count += 1
                continue
            (length,) = struct.unpack('<H', lenbytes)

            if length == 0 or length > MAX_AUDIO_LEN:
                desync_count += 1
                continue

            audio_data = read_exact(ser, length, timeout_s=0.5)
            if audio_data is None or len(audio_data) < length:
                desync_count += 1
                continue

            wf.writeframes(audio_data)
            packet_count += 1

        else:
            desync_count += 1
            continue

except KeyboardInterrupt:
    print(f"\nStopping... good packets: {packet_count}, desync events: {desync_count}")

finally:
    wf.close()
    physio_log.close()
    print("Saved live_audio_continuous.wav and live_physio_log.csv")