"""
output_handler_dualturn.py

Fixes applied vs previous version:
  1. Logging rewritten for DualTurn — no p_now/p_future/silence_frames VAP columns.
     EventLogger: eot_u, hold_u, bot_a, vad_u, vad_a, fvad_u_240, action, silent_frames
     TurnLogger:  eot_u_at_trigger, bot_a_at_trigger, hold_u_at_trigger,
                  vad_u_at_trigger, fvad_u_240_at_trigger, action_at_trigger,
                  silent_frames_at_trigger, silence_ms_at_trigger
  2. consecutive_silent_frames zeroed BEFORE being recorded, fixed.
     Now captured into trigger_silent_frames before reset.
  3. BC no longer sets agent_speaking — it's a background sound, not a floor claim.
     This prevents user BC audio from killing it via the interruption path.
  4. Post-BC guard: 2s window after a BC fires during which ST cannot trigger.
     Prevents the model interpreting agent's BC as a completed agent turn.
  5. consecutive_silent_frames does NOT accumulate during self.processing.
     Prevents the counter reaching MIN_SILENT_FRAMES while a turn is in-flight,
     causing an immediate re-trigger the moment processing finishes.
  6. user_has_spoken simplified: just vad_u > 0.5 (not gated on asr_buffer).
  7. HOLD dominance applied in heuristic (dualturn_predictor.py).
"""

import threading
import time
import csv
import random
from datetime import datetime
import ollama
import input_handler as ih
from tts_handler import TTSHandler, agent_speaking
from dualturn_predictor import AgentAction, TurnSignals, HeuristicConfig
import queue as _queue

SYSTEM_NAME = "DualTurn"
VAD_U_THRESH = HeuristicConfig.VAD_THRESH  # 0.5


# ── EventLogger — DualTurn native columns ─────────────────────────────────

class EventLogger:
    """
    Columns:
      event_id, timestamp_ms, event_type,
      eot_u, hold_u, bot_a, vad_u, vad_a, fvad_u_240,
      action, silent_frames, asr_buf, value, turn_id
    """
    def __init__(self, filename=None):
        if filename is None:
            filename = (
                f"Logs/eventLogger/events_{SYSTEM_NAME}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
        self.f = open(filename, 'w', newline='', encoding="utf-8")
        self.writer = csv.writer(self.f)
        self.writer.writerow([
            'event_id', 'timestamp_ms', 'event_type',
            'eot_u', 'hold_u', 'bot_a',
            'vad_u', 'vad_a', 'fvad_u_240',
            'action', 'silent_frames',
            'asr_buf', 'value', 'turn_id',
        ])
        self.event_id = 0
        self.lock = threading.Lock()
        self.session_start = time.time()
        print(f"[EventLog] → {filename}")

    def log(self, event_type: str, sig: 'TurnSignals | None' = None,
            silent_frames: int = 0, asr_buf: int = 0,
            value: str = '', turn_id: int = 0):
        with self.lock:
            self.event_id += 1
            ts_ms = round((time.time() - self.session_start) * 1000, 1)
            if sig is not None:
                self.writer.writerow([
                    self.event_id, ts_ms, event_type,
                    round(sig.eot_u, 4), round(sig.hold_u, 4),
                    round(sig.bot_a, 4), round(sig.vad_u, 4),
                    round(sig.vad_a, 4), round(sig.fvad_u_240, 4),
                    sig.action.value, silent_frames,
                    asr_buf, value, turn_id,
                ])
            else:
                self.writer.writerow([
                    self.event_id, ts_ms, event_type,
                    '', '', '', '', '', '', '', silent_frames,
                    asr_buf, value, turn_id,
                ])
            self.f.flush()


# ── TurnLogger — DualTurn native columns ──────────────────────────────────

class TurnLogger:
    """
    Turn-level CSV. DualTurn-specific trigger columns replace p_now/p_future.
    Latency columns preserved identically for cross-system comparison.
    """
    def __init__(self, filename=None):
        if filename is None:
            filename = (
                f"Logs/turnLogger/turns_{SYSTEM_NAME}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
        self.f = open(filename, 'w', newline='', encoding="utf-8")
        self.writer = csv.writer(self.f)
        self.writer.writerow([
            'turn_id', 'system', 'timestamp',
            # trigger signals
            'action_at_trigger',
            'eot_u_at_trigger',
            'bot_a_at_trigger',
            'hold_u_at_trigger',
            'vad_u_at_trigger',
            'fvad_u_240_at_trigger',
            'silent_frames_at_trigger',
            'silence_ms_at_trigger',
            # content
            'user_transcript', 'user_word_count',
            # latency (identical to VAP version for comparison)
            'trigger_to_transcript_ms',
            'transcript_to_first_token_ms',
            'first_token_to_first_audio_ms',
            'total_time_to_first_audio_ms',
            # response
            'agent_response_text',
            'in_natural_window',       # 1 if first audio in 200-800ms
            'false_trigger',           # 1 if transcript empty or < 3 words
            'tts_completed',
            # interruption
            'user_interrupted_agent',
            'agent_stop_latency_ms',
            'agent_stopped_correctly', # 1 if stop < 500ms
            # backchannel
            'bc_produced_this_turn',
            'bc_text',
            'notes',
        ])
        self.turn_id = 0
        self.lock = threading.Lock()
        print(f"[TurnLog]  → {filename}")

    def log(self, data: dict) -> int:
        with self.lock:
            self.turn_id += 1
            self.writer.writerow([
                self.turn_id, SYSTEM_NAME, datetime.now().isoformat(),
                data.get('action_at_trigger', ''),
                data.get('eot_u_at_trigger', ''),
                data.get('bot_a_at_trigger', ''),
                data.get('hold_u_at_trigger', ''),
                data.get('vad_u_at_trigger', ''),
                data.get('fvad_u_240_at_trigger', ''),
                data.get('silent_frames_at_trigger', ''),
                data.get('silence_ms_at_trigger', ''),
                data.get('user_transcript', ''),
                data.get('user_word_count', ''),
                data.get('trigger_to_transcript_ms', ''),
                data.get('transcript_to_first_token_ms', ''),
                data.get('first_token_to_first_audio_ms', ''),
                data.get('total_time_to_first_audio_ms', ''),
                data.get('agent_response_text', ''),
                data.get('in_natural_window', ''),
                data.get('false_trigger', ''),
                data.get('tts_completed', ''),
                data.get('user_interrupted_agent', 0),
                data.get('agent_stop_latency_ms', ''),
                data.get('agent_stopped_correctly', ''),
                data.get('bc_produced_this_turn', 0),
                data.get('bc_text', ''),
                data.get('notes', ''),
            ])
            self.f.flush()
            return self.turn_id


# ── OutputHandler ─────────────────────────────────────────────────────────

class OutputHandler:
    def __init__(self, input_handler, whisper_model):
        self.input_handler = input_handler
        self.whisper = whisper_model
        self.running = True
        self.processing = False

        self.tts = TTSHandler()
        self.event_log = EventLogger()
        self.turn_log = TurnLogger()

        self.current_turn_id = 0
        self.interrupt_start_time = None
        self.user_interrupted_during_tts = False

        # BC tracking for turn log
        self._bc_produced_this_turn = 0
        self._bc_text_this_turn = ''

        self._t_first_audio = None
        self._tts_start_wall = None
        self._first_audio_lock = threading.Lock()

    # ── Main loop ──────────────────────────────────────────────────────────

    def listen_for_actions(self):
        print("[OutputHandler] DualTurn — listening for actions")

        print(f"{'='*50}\n")
        INTRO = "Hi! I am Alisha, your personal therapist at Carewell. How can I help you?"
        print(f"Alisha: {INTRO}")
        print(f"{'='*50}\n")

        agent_speaking.set()
        self.tts.speak_sentence(INTRO, None)
        agent_speaking.clear()

        predictor = ih.dualturn_predictor
        user_has_spoken = False

        # ── Silence dwell counter ──────────────────────────────────────────
        # Counts consecutive 240ms frames where DualTurn reports vad_u < 0.5.
        # Resets immediately when vad_u >= 0.5 (user speaking).
        # Does NOT accumulate while self.processing is True — prevents the
        # counter reaching threshold during Whisper+LLM+TTS and immediately
        # re-triggering when processing ends.
        # MIN_SILENT_FRAMES = 3 → 720ms minimum confirmed silence before ST fires.
        MIN_SILENT_FRAMES = 2
        consecutive_silent_frames = 0

        # ── Post-BC guard ──────────────────────────────────────────────────
        # After a BC fires, suppress ST for POST_BC_GUARD_SEC seconds.
        # Reason: the model sees agent audio in the context window immediately
        # after BC and may fire eot_u high (agent just went silent → EOT-like).
        POST_BC_GUARD_SEC = 0.2
        _last_bc_time = 0.0
        BC_COOLDOWN_SEC = 7.0

        # VAD edge tracking for logging
        prev_vad_u = False
        # track both user and agent overlap
        #prev_both_speaking =False
        #first_overlap_time = 0.0
        while self.running:

            sig: TurnSignals | None = predictor.get_action(timeout=0.12)
            if sig is None:
                continue

            action      = sig.action
            agent_state = agent_speaking.is_set()
            vad_u_bool  = sig.vad_u > VAD_U_THRESH
            now_t       = time.time()
            
            #####
            #both_speaking = sig.vad_u > VAD_U_THRESH and sig.vad_a > VAD_U_THRESH
            
            #if prev_both_speaking ==False or both_speaking ==False:
            #    first_overlap_time = now_t

            #prev_both_speaking = both_speaking

            # ── user_has_spoken — just vad_u, no asr_buffer gate ──────────
            if vad_u_bool:
                print("user vad", sig.vad_u)
                user_has_spoken = True

            # ── Silence dwell counter ──────────────────────────────────────
            # Only count when NOT processing a turn — prevents stale counter
            # causing immediate re-trigger after a turn completes.
            if not self.processing:
                if vad_u_bool:
                    consecutive_silent_frames = 0
                else:
                    consecutive_silent_frames += 1
            else:
                # Turn in flight — keep counter at 0 so it starts fresh
                consecutive_silent_frames = 0

            # ── VAD edge logging ───────────────────────────────────────────
            if vad_u_bool != prev_vad_u:
                if vad_u_bool:
                    self.event_log.log(
                        'VAD_USER_START', sig,
                        silent_frames=0,
                        asr_buf=len(ih.asr_buffer),
                        turn_id=self.current_turn_id
                    )

                    if agent_state:
                        self.interrupt_start_time = now_t
                        print("interruption start time", self.interrupt_start_time)
                        self.user_interrupted_during_tts = True
                        print("f_vad_u_240:", sig.fvad_u_240)
                        self.event_log.log(
                            'USER_INTERRUPTION', sig,
                            asr_buf=len(ih.asr_buffer),
                            turn_id=self.current_turn_id
                        )
                else:
                    self.event_log.log(
                        'VAD_USER_STOP', sig,
                        asr_buf=len(ih.asr_buffer),
                        turn_id=self.current_turn_id
                    )
            prev_vad_u = vad_u_bool

            # ── Debug print ────────────────────────────────────────────────
            if not self.processing:
                post_bc_active = (now_t - _last_bc_time) < POST_BC_GUARD_SEC
                print(
                    f"[DT] {action.value:2s} | "
                    f"eot={sig.eot_u:.2f} hold={sig.hold_u:.2f} "
                    f"bot_a={sig.bot_a:.2f} | "
                    f"vad_u={sig.vad_u:.2f} vad_a={sig.vad_a:.2f} | "
                    f"fvad={sig.fvad_u_240:.2f} bc_u={sig.bc_u:.2f} | "
                    f"sf={consecutive_silent_frames}/{MIN_SILENT_FRAMES} | "
                    f"buf={len(ih.asr_buffer)}"
                    + (" [post-BC guard]" if post_bc_active else "")
                )

            # ══════════════════════════════════════════════════════════════
            # ACTION DISPATCH
            # ══════════════════════════════════════════════════════════════

            # ── SL: agent yields floor immediately ────────────────────────
            #if ((now_t - first_overlap_time)> 1.0) or (action == AgentAction.SL and agent_state):
            if (action == AgentAction.SL and agent_state):
                #print("now_t:", now_t, "first_overlap_time:", first_overlap_time, "action:", action, "now_t - first_overlap_time:", now_t - first_overlap_time, "agent_state:", agent_state)
                agent_speaking.clear()
                print("interrupted by user during TTS, yielding floor")
                self.event_log.log(
                    'DT_SL_YIELD', sig,
                    asr_buf=len(ih.asr_buffer),
                    value='overlap>1s:agent_yielded',
                    turn_id=self.current_turn_id
                )
                continue

            # ── CT: short overlap, agent holds — no action needed ─────────
            if action == AgentAction.CT:
                self.event_log.log(
                    'DT_CT_HOLD', sig,
                    asr_buf=len(ih.asr_buffer),
                    value='overlap<1s:agent_continues',
                    turn_id=self.current_turn_id
                )
                continue

            # ── BC: agent brief vocalization ──────────────────────────────
            # FIX: does NOT set agent_speaking — BC is not a floor claim.
            # The interruption path in input_handler clears agent_speaking
            # when it detects user energy. If we set it here, user saying
            # "mm-hmm" back kills the BC. Instead TTS plays independently.
            if (action == AgentAction.BC and
                    not agent_state and
                    not self.processing and
                    user_has_spoken and
                    (now_t - _last_bc_time) >= BC_COOLDOWN_SEC):
                _last_bc_time = now_t
                self.event_log.log(
                    'DT_BC_TRIGGERED', sig,
                    asr_buf=len(ih.asr_buffer),
                    value=f'bc_u={sig.bc_u:.3f}',
                    turn_id=self.current_turn_id
                )
                threading.Thread(
                    target=self._produce_backchannel,
                    daemon=True
                ).start()
                continue

            # ── CL: mid-turn pause — wait ──────────────────────────────────
            if action == AgentAction.CL:
                continue

            # ── ST: turn trigger ───────────────────────────────────────────
            #
            # Conditions (all must be true):
            #   action == ST           — eot_u>0.5 AND bot_a>0.5 (heuristic)
            #   silence confirmed      — consecutive_silent_frames >= MIN
            #   not processing         — no turn in flight
            #   user_has_spoken        — startup guard
            #   has_audio              — something to transcribe
            #   post-BC guard clear    — prevent BC triggering a turn
            #
            if action == AgentAction.ST:
                #has_audio         = len(ih.asr_buffer) > 3200
                #has_transcript    = len(ih.transcript_buffer) > 0
                silence_confirmed = consecutive_silent_frames >= MIN_SILENT_FRAMES
                post_bc_clear     = (now_t - _last_bc_time) >= POST_BC_GUARD_SEC
                #print( "silence_confirmed:", silence_confirmed, "post_bc_clear:", post_bc_clear, "has_transcript:", ih.has_transcript, "asr_buf:", len(ih.asr_buffer)   )
                if (not self.processing and
                        user_has_spoken and
                        silence_confirmed and post_bc_clear and 
                        (ih.has_transcript or  (len(ih.asr_buffer) > 3200) ) ):

                    # Capture counter value BEFORE zeroing it
                    trigger_silent_frames = consecutive_silent_frames
                    trigger_silence_ms    = round(trigger_silent_frames * 240, 1)
                    trigger_time          = now_t

                    # Now reset
                    consecutive_silent_frames = 0
                    self.processing = True
                    self.user_interrupted_during_tts = False
                    self._bc_produced_this_turn = 0
                    self._bc_text_this_turn = ''

                    self.event_log.log(
                        'DT_ST_TRIGGER', sig,
                        silent_frames=trigger_silent_frames,
                        asr_buf=len(ih.asr_buffer),
                        value=(
                            f'eot_u={sig.eot_u:.3f},'
                            f'bot_a={sig.bot_a:.3f},'
                            f'hold_u={sig.hold_u:.3f},'
                            f'sf={trigger_silent_frames}'
                        ),
                        turn_id=self.current_turn_id + 1
                    )

                    print(
                        f"\n>>> TURN END — ST | "
                        f"eot_u={sig.eot_u:.3f} bot_a={sig.bot_a:.3f} "
                        f"hold_u={sig.hold_u:.3f} | "
                        f"sf={trigger_silent_frames} "
                        f"({trigger_silence_ms}ms) | "
                        f"buf={len(ih.asr_buffer)}"
                    )

                    threading.Thread(
                        target=self.process_turn,
                        args=(trigger_time, sig,
                              trigger_silent_frames, trigger_silence_ms),
                        daemon=True
                    ).start()

    # ── Backchannel ────────────────────────────────────────────────────────

    def _produce_backchannel(self):
        """
        Speak a short affirmative WITHOUT setting agent_speaking.
        BC is a background sound — it does not claim the floor.
        Not setting agent_speaking means:
          - input_handler interruption path won't fire if user speaks
          - the main loop's agent_state check won't block other actions
          - DualTurn's context window gets the BC audio naturally via
            agent_audio_buffer (TTS handler writes to it regardless)
        """
        phrases = ["humm", "I see.", "Right.", "Go on.", "Okay."]
        bc_text = random.choice(phrases)
        print(f"\n[BC] {bc_text}")

        # Speak directly — no agent_speaking flag
        self.tts.speak_sentence(bc_text, on_first_audio=None, bypass_agent_flag=True)

        self._bc_produced_this_turn += 1
        self._bc_text_this_turn = bc_text

        self.event_log.log(
            'DT_BC_PLAYED',
            value=f'text={bc_text}',
            turn_id=self.current_turn_id
        )

    # ── TTS queue worker — single thread, guaranteed order ────────────────

    def _tts_worker(self, tts_queue, trigger_time):
        is_first = True
        while True:
            sentence = tts_queue.get()
            if sentence is None:   # SENTINEL
                break

            if not agent_speaking.is_set():
                print(f"\n[TTS worker] Agent speaking cleared — stopping TTS queue")
                # Drain remaining queued sentences so queue doesn't block
                try:
                    while True:
                        tts_queue.get_nowait()
                except Exception:
                    pass
                break   # ← exit worker entirely

            def on_first_audio(tt=trigger_time):
                with self._first_audio_lock:
                    if self._t_first_audio is None:
                        self._tts_start_wall = time.time()
                        self._t_first_audio  = (time.time() - tt) * 1000

            self.tts.speak_sentence(
                sentence,
                on_first_audio=on_first_audio if is_first else None
            )
            is_first = False

    # ── process_turn ───────────────────────────────────────────────────────

    def process_turn(self, trigger_time: float, trigger_sig: TurnSignals,
                     trigger_silent_frames: int, trigger_silence_ms: float):

        turn_data = {
            'action_at_trigger':       trigger_sig.action.value,
            'eot_u_at_trigger':        round(trigger_sig.eot_u, 4),
            'bot_a_at_trigger':        round(trigger_sig.bot_a, 4),
            'hold_u_at_trigger':       round(trigger_sig.hold_u, 4),
            'vad_u_at_trigger':        round(trigger_sig.vad_u, 4),
            'fvad_u_240_at_trigger':   round(trigger_sig.fvad_u_240, 4),
            'silent_frames_at_trigger': trigger_silent_frames,
            'silence_ms_at_trigger':   trigger_silence_ms,
        }

        # Step 1: Transcribe
        t0 = time.time()
        transcript = ih.get_full_transcript(self.whisper)
        t_whisper  = (time.time() - t0) * 1000

        word_count = len(transcript.split()) if transcript else 0
        turn_data['trigger_to_transcript_ms'] = round(t_whisper, 1)
        turn_data['user_transcript']  = transcript
        turn_data['user_word_count']  = word_count

        print(f"[Turn] Transcript ({word_count}w) in {t_whisper:.0f}ms")

        if not transcript.strip():
            self.event_log.log(
                'FALSE_TRIGGER', trigger_sig,
                silent_frames=trigger_silent_frames,
                asr_buf=0,
                value='empty_transcript',
                turn_id=self.current_turn_id + 1
            )
            turn_data['false_trigger'] = 1
            self.turn_log.log(turn_data)
            self.processing = False
            return

        turn_data['false_trigger'] = 1 if word_count < 3 else 0

        words = transcript.split()
        if len(words) > 150:
            transcript = " ".join(words[-150:])

        print(f"\nUser: {transcript}")
        print(f"[Whisper: {t_whisper:.0f}ms]")

        # Step 2: LLM streaming → TTS queue
        tts_queue = _queue.Queue()

        with self._first_audio_lock:
            self._t_first_audio  = None
            self._tts_start_wall = None

        if ih.is_user_speaking:
            self.processing = False
            return

        agent_speaking.set()

        # Start TTS worker BEFORE LLM loop — it waits on queue
        # First sentence starts playing the moment it arrives in queue
        tts_thread = threading.Thread(
            target=self._tts_worker,
            args=(tts_queue, trigger_time),
            daemon=True
        )
        tts_thread.start()

        self.event_log.log(
            'AGENT_SPEAKING_START', trigger_sig,
            silent_frames=trigger_silent_frames,
            turn_id=self.current_turn_id + 1
        )
        print("Alisha: ", end="", flush=True)

        t1 = time.time()
        t_first_token = None
        full_response = ""
        sentence_buffer = ""

        response = ollama.chat(
            model="phi3:mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Alisha, a warm therapist at Carewell. "
                        "Reply warmly in 1-2 sentence only. No more."
                    )
                },
                {"role": "user", "content": transcript}
            ],
            stream=True
        )

        for chunk in response:
            # Check interruption on every token — stops LLM immediately
            if not agent_speaking.is_set():
                break

            token = chunk['message']['content']
            print(token, end="", flush=True)
            full_response   += token
            sentence_buffer += token

            if t_first_token is None:
                t_first_token = (time.time() - t1) * 1000

            if any(sentence_buffer.rstrip().endswith(p)
                   for p in ['.', '!', '?', '...']):
                sentence = sentence_buffer.strip()
                sentence_buffer = ""
                if sentence:
                    tts_queue.put(sentence)   # sequential — order guaranteed

        # Flush any remaining partial sentence
        if sentence_buffer.strip() and agent_speaking.is_set():
            tts_queue.put(sentence_buffer.strip())

        # Signal worker to stop after draining queue
        tts_queue.put(None)   # SENTINEL
        tts_thread.join()     # wait for all audio to finish playing

        print()
        agent_speaking.clear()
        self.event_log.log(
            'AGENT_SPEAKING_END', trigger_sig,
            silent_frames=trigger_silent_frames,
            turn_id=self.current_turn_id + 1
        )

        # Step 3: Metrics
        t_first_token = t_first_token or 0.0

        with self._first_audio_lock:
            t_first_audio = self._t_first_audio

        total_first_audio = (t_first_audio if t_first_audio else
                             (time.time() - trigger_time) * 1000)

        in_natural   = 1 if 200 <= total_first_audio <= 800 else 0
        tts_status   = 'completed' if self.tts.available else 'text-only'

        interrupt_stop_ms = ''
        agent_stopped_ok  = ''
        if (self.user_interrupted_during_tts and
                self.interrupt_start_time and self._tts_start_wall):
            interrupt_stop_ms = round(
                (time.time() - self.interrupt_start_time) * 1000, 1)
            print("interruption stop time ", interrupt_stop_ms)
            agent_stopped_ok = 1 if interrupt_stop_ms < 500 else 0

        turn_data.update({
            'transcript_to_first_token_ms':  round(t_first_token, 1),
            'first_token_to_first_audio_ms': round(
                total_first_audio - t_whisper - t_first_token, 1
            ) if t_first_audio else '',
            'total_time_to_first_audio_ms':  round(total_first_audio, 1),
            'agent_response_text':           full_response,
            'in_natural_window':             in_natural,
            'tts_completed':                 tts_status,
            'user_interrupted_agent':        1 if self.user_interrupted_during_tts else 0,
            'agent_stop_latency_ms':         interrupt_stop_ms,
            'agent_stopped_correctly':       agent_stopped_ok,
            'bc_produced_this_turn':         self._bc_produced_this_turn,
            'bc_text':                       self._bc_text_this_turn,
        })

        self.current_turn_id = self.turn_log.log(turn_data)

        t_total = (time.time() - trigger_time) * 1000
        print(
            f"[Whisper {t_whisper:.0f}ms | "
            f"LLM first {t_first_token:.0f}ms | "
            f"First audio {total_first_audio:.0f}ms | "
            f"Total {t_total:.0f}ms | "
            f"Natural={'✓' if in_natural else '✗'}]\n"
        )

        self.processing = False
        self.user_interrupted_during_tts = False

    def start(self):
        print("[OutputHandler] DualTurn mode")
        self.listen_for_actions()