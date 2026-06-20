"""
input_handler.py — DualTurn version.

Changes from VAP version
-------------------------
  1. No TCP socket to VAP server (socket.connect removed).
  2. send_to_vap() replaced by send_to_dualturn() — calls
     dualturn_predictor.push(user_chunk, agent_chunk) directly.
  3. A module-level DualTurnPredictor instance is created here so
     output_handler can import it as ih.dualturn_predictor.
  4. Everything else (ASR, VAD, AudioRecorder, transcription) unchanged.

Search for '# DUALTURN' to find every changed line.
"""

import sounddevice as sd
import numpy as np
import threading
from collections import deque
import time
import queue
from tts_handler import (
    agent_speaking,
    agent_audio_buffer,
    agent_audio_lock
)

import wave
import os

# DUALTURN: import predictor
from dualturn_predictor import DualTurnPredictor

SAMPLE_RATE = 16000
AGENT_CHUNK_SAMPLES = 240
USER_CHUNK_SAMPLES = 160



# ── Shared state ──────────────────────────────────────────────────────────
asr_buffer = []
asr_buffer_lock = threading.Lock()

transcript_buffer = []
has_transcript = False
transcript_buffer_lock = threading.Lock()

whisper_lock = threading.Lock()

is_user_speaking = False
vad_silence_start = None

transcribe_queue = queue.Queue()

VAD_THRESHOLD = 0.02
SILENCE_TOLERANCE = 20
TRANSCRIBE_CHUNK = 16000 * 8

# DUALTURN: module-level predictor — output_handler imports this
dualturn_predictor: DualTurnPredictor = DualTurnPredictor(
    device="cpu",        # change to "cuda" if GPU available
)


# ── AudioRecorder — UNCHANGED ─────────────────────────────────────────────

class AudioRecorder:
    AGENT_SR = 24000
    REC_SR   = 16000

    def __init__(self, session_id: str):
        os.makedirs("Logs/audio", exist_ok=True)
        filename = f"Logs/audio/audio_{session_id}.wav"

        self._wav = wave.open(filename, 'w')
        self._wav.setnchannels(2)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.REC_SR)

        self._user_buf  = []
        self._agent_buf = []
        self._buf_lock  = threading.Lock()

        self._running = True
        self._writer = threading.Thread(
            target=self._writer_loop,
            daemon=True,
            name="AudioRecWriter"
        )
        self._writer.start()
        print(f"[AudioRec]  → {filename}")

    def write_user(self, chunk: np.ndarray):
        pcm = (chunk * 32767).astype(np.int16)
        with self._buf_lock:
            self._user_buf.extend(pcm.tolist())

    def write_agent(self, chunk: np.ndarray):
        from scipy.signal import resample_poly
        chunk_16k = resample_poly(chunk.astype(np.float32), up=2, down=3)
        pcm = (chunk_16k * 32767).astype(np.int16)
        with self._buf_lock:
            self._agent_buf.extend(pcm.tolist())

    def _writer_loop(self):
        FLUSH_SAMPLES = self.REC_SR // 10
        while self._running:
            time.sleep(0.1)
            with self._buf_lock:
                n_user  = len(self._user_buf)
                n_agent = len(self._agent_buf)
                n = min(FLUSH_SAMPLES, n_user)
                if n == 0:
                    continue
                user_samples  = self._user_buf[:n]
                agent_samples = (self._agent_buf[:n] if n_agent >= n
                                 else self._agent_buf + [0] * (n - n_agent))
                del self._user_buf[:n]
                del self._agent_buf[:min(n, n_agent)]
            stereo = np.zeros(n * 2, dtype=np.int16)
            stereo[0::2] = np.array(user_samples,  dtype=np.int16)
            stereo[1::2] = np.array(agent_samples[:n], dtype=np.int16)
            if self._wav._file is not None:
                self._wav.writeframes(stereo.tobytes())

    def close(self):
        self._running = False
        self._writer.join(timeout=2)
        with self._buf_lock:
            n = max(len(self._user_buf), len(self._agent_buf))
            if n > 0:
                u = self._user_buf  + [0] * max(0, n - len(self._user_buf))
                a = self._agent_buf + [0] * max(0, n - len(self._agent_buf))
                stereo = np.zeros(n * 2, dtype=np.int16)
                stereo[0::2] = np.array(u[:n], dtype=np.int16)
                stereo[1::2] = np.array(a[:n], dtype=np.int16)
                if self._wav._file is not None:
                    self._wav.writeframes(stereo.tobytes())
        if self._wav._file is not None:
            self._wav.close()


audio_recorder: 'AudioRecorder | None' = None


# ── Module-level functions — UNCHANGED ────────────────────────────────────

def incremental_transcriber(whisper_model, running_flag):
    global has_transcript
    while running_flag[0]:
        try:
            audio = transcribe_queue.get(timeout=0.5)
            with whisper_lock:
                segments, _ = whisper_model.transcribe(
                    audio, language="en", vad_filter=True
                )
            text = " ".join([s.text.strip() for s in segments])
            if text.strip():
                with transcript_buffer_lock:
                    transcript_buffer.append(text)
                print(f"[Incremental] {text}")
                has_transcript = True
        except queue.Empty:
            continue


def get_full_transcript(whisper_model):
    global has_transcript
    with asr_buffer_lock:
        remaining_audio = np.array(asr_buffer, dtype=np.float32)
        asr_buffer.clear()
    remaining_text = ""
    if len(remaining_audio) > 3200:
        with whisper_lock:
            segments, _ = whisper_model.transcribe(
                remaining_audio, language="en", vad_filter=True
            )
        remaining_text = " ".join([s.text.strip() for s in segments])
    with transcript_buffer_lock:
        parts = transcript_buffer.copy()
        transcript_buffer.clear()
        has_transcript = False
    if remaining_text.strip():
        parts.append(remaining_text)
    return " ".join(parts).strip()


# ── InputHandler ──────────────────────────────────────────────────────────

class InputHandler:
    def __init__(self, whisper_model, session_id: str):
        global audio_recorder

        # DUALTURN: no TCP socket connection needed
        print("[InputHandler] DualTurn mode — no VAP socket")

        self.whisper_model = whisper_model
        self.running = True
        self.running_flag = [True]

        self.silence_frames = 0
        self.send_queue  = deque(maxlen=50)
        self.buffer_lock = threading.Lock()

        audio_recorder = AudioRecorder(session_id)

        # DUALTURN: start predictor (loads model)
        dualturn_predictor.start()

    def audio_callback(self, indata, frames, time_info, status):
        global is_user_speaking, vad_silence_start
        chunk = indata[:, 0].astype(np.float32)
        energy = np.sqrt(np.mean(chunk**2))

        if energy > VAD_THRESHOLD:
            #if not is_user_speaking:
            #   agent_speaking.clear()
            is_user_speaking = True
            self.silence_frames = 0
            vad_silence_start = None
        else:
            self.silence_frames += 1
            if self.silence_frames > SILENCE_TOLERANCE:
                if is_user_speaking:
                    vad_silence_start = time.time()
                is_user_speaking = False

        with asr_buffer_lock:
            if is_user_speaking:
                asr_buffer.extend(chunk.tolist())
                if len(asr_buffer) >= TRANSCRIBE_CHUNK:
                    audio_to_transcribe = np.array(asr_buffer, dtype=np.float32)
                    asr_buffer.clear()
                    transcribe_queue.put(audio_to_transcribe)

        with self.buffer_lock:
            self.send_queue.append(chunk.copy())

        if audio_recorder is not None:
            audio_recorder.write_user(chunk)

    # DUALTURN: replaces send_to_vap() — same threading pattern, no socket
    def send_to_dualturn(self):
        """
        Consumes audio chunks from send_queue and pushes them to
        DualTurnPredictor, exactly mirroring what send_to_vap() did
        with the TCP socket.
        """
        while self.running:
            chunk_to_send = None
            with self.buffer_lock:
                if self.send_queue:
                    chunk_to_send = self.send_queue.popleft()

            if chunk_to_send is not None:
                user_chunk = chunk_to_send.astype(np.float32)

                with agent_audio_lock:
                    available = min(len(agent_audio_buffer), AGENT_CHUNK_SAMPLES)
                    samples = [agent_audio_buffer.popleft() for _ in range(available)]

                if available < AGENT_CHUNK_SAMPLES:
                    samples.extend([0.0] * (AGENT_CHUNK_SAMPLES - available))

                agent_chunk = np.array(samples, dtype=np.float32)

                # DUALTURN: direct in-process call instead of socket.sendall()
                dualturn_predictor.push(user_chunk, agent_chunk)

            else:
                time.sleep(0.001)

    def start(self):
        threading.Thread(
            target=incremental_transcriber,
            args=(self.whisper_model, self.running_flag),
            daemon=True,
            name="IncrementalTranscriber"
        ).start()

        # DUALTURN: renamed thread
        threading.Thread(
            target=self.send_to_dualturn,
            daemon=True,
            name="DualTurnSender"
        ).start()

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=USER_CHUNK_SAMPLES,
            dtype='float32',
            callback=self.audio_callback,
            device=1
        )
        print("Microphone stream starting...")
        with self.stream:
            while self.running:
                sd.sleep(100)

    def stop(self):
        self.running = False
        self.running_flag[0] = False
        dualturn_predictor.stop()  # DUALTURN
        if audio_recorder is not None:
            audio_recorder.close()