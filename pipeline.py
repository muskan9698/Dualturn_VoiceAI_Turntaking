"""
pipeline.py — DualTurn version.

Changes from VAP version
-------------------------
  1. No ConnectionRefusedError guard for VAP server — DualTurn is in-process.
  2. SYSTEM_NAME propagated from output_handler_dualturn.
  3. No sleep between input and output thread start (no socket warmup needed).
"""
import onnxruntime as ort
ort.preload_dlls()  # handles all DLL loading automatically
import threading
import time
import os
from datetime import datetime
from faster_whisper import WhisperModel
from input_handler import InputHandler
from output_handler import OutputHandler, SYSTEM_NAME
from tts_handler import agent_speaking


def check_ollama():
    try:
        import ollama
        ollama.list()
        print("Ollama running ✓")
        return True
    except Exception:
        print("ERROR: Ollama not running. Run: ollama serve")
        return False


def main():
    session_id = f"{SYSTEM_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    for d in ["Logs/eventLogger", "Logs/turnLogger", "Logs/audio"]:
        os.makedirs(d, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"DualTurn Turn-Taking Pipeline — System: {SYSTEM_NAME}")
    print(f"Session: {session_id}")

    if not check_ollama():
        return

    print("Loading Whisper...")
    whisper = WhisperModel("tiny.en", device="cuda", compute_type="float16")
    print("Whisper loaded ✓")

    # DualTurn is in-process — no external server needed
    input_handler  = InputHandler(whisper, session_id)
    output_handler = OutputHandler(input_handler, whisper)

    t1 = threading.Thread(
        target=input_handler.start,
        daemon=True,
        name="MicCapture"
    )
    t3 = threading.Thread(
        target=output_handler.start,
        daemon=True,
        name="TurnProcessor"
    )

    t1.start()
    # DualTurn: no socket warmup needed — model is already loaded in InputHandler.__init__
    time.sleep(0.5)
    t3.start()

    print("\nPipeline running. Speak naturally.\n")
    print("NOTE: Wear headphones to avoid TTS feedback into microphone.\n")

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping pipeline...")
        input_handler.stop()
        output_handler.running = False
        print(f"Logs saved — session: {session_id}")
        print("  Logs/eventLogger/  Logs/turnLogger/  Logs/audio/")


if __name__ == "__main__":
    main()