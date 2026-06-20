"""
dualturn_predictor.py

In-process DualTurn turn-taking predictor.

Model:   anyreach-ai/dualturn-qwen2.5-mimi-0.5B
Install: pip install transformers torch torchaudio safetensors

─── Model API (HuggingFace model card) ───────────────────────────────────────
  model = AutoModel.from_pretrained(
      "anyreach-ai/dualturn-qwen2.5-mimi-0.5B", trust_remote_code=True)
  out = model(wav_tensor_[2,T], sr=16000)   # model resamples to 24kHz internally

  out.vad_probs   [B, T, 2]   index 0=user, 1=agent
  out.fvad_probs  [B, T, 8]   user horizons [0:4], agent [4:8]
                               horizons: 240/480/960/2000ms
  out.eot_probs   [B, T, 2]
  out.bot_probs   [B, T, 2]
  out.hold_probs  [B, T, 2]
  out.bc_probs    [B, T, 2]

  Frame rate 12.5 Hz. Stride 3 frames = 240ms.
  We take [:, -1, :] — last frame of each stride.

─── Heuristic (paper §2.4) ───────────────────────────────────────────────────
  ST:   eot_u > 0.5  AND  bot_a > 0.5
  CL:   hold_u > 0.5   (mid-turn pause)
  SL:   vad_u > 0.5  AND  vad_a > 0.5  AND  fvad_u_240 > 0.5
  CT:   vad_u > 0.5  AND  vad_a > 0.5  AND  fvad_u_240 < 0.5
  BC:   bc_u  > 0.5  AND  vad_u > 0.5  AND  vad_a < 0.5

  HOLD dominance guard (intermediate checkpoint fix):
    The released checkpoint is intermediate and sometimes produces
    eot_u > 0.5 AND hold_u > 0.5 simultaneously (should be mutually
    exclusive by training construction). When hold_u > eot_u + 0.2
    we treat the frame as CL — HOLD is the stronger signal.

─── Audio accumulation ───────────────────────────────────────────────────────
  push(user_chunk_16k, agent_chunk_16k)  — called every 10ms (160 samples)
  → rolling 5s deque per channel (80,000 samples)
  → every 3,840 samples (240ms) → snapshot dispatched to infer thread
  → model receives full 5s context each step (no manual resample needed)
"""

from __future__ import annotations

import threading
import time
import queue
import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AgentAction(str, Enum):
    ST = "ST"   # Start-Talking
    CL = "CL"   # Continue-Listening
    SL = "SL"   # Start-Listening  (yield floor)
    CT = "CT"   # Continue-Talking (hold floor through short overlap)
    BC = "BC"   # Backchannel


@dataclass
class TurnSignals:
    action: AgentAction

    # user channel (ch0)
    eot_u:       float = 0.0
    hold_u:      float = 0.0
    bot_u:       float = 0.0
    bc_u:        float = 0.0
    vad_u:       float = 0.0
    fvad_u_240:  float = 0.0
    fvad_u_480:  float = 0.0
    fvad_u_960:  float = 0.0
    fvad_u_2000: float = 0.0

    # agent channel (ch1)
    eot_a:       float = 0.0
    hold_a:      float = 0.0
    bot_a:       float = 0.0
    bc_a:        float = 0.0
    vad_a:       float = 0.0
    fvad_a_240:  float = 0.0
    fvad_a_480:  float = 0.0
    fvad_a_960:  float = 0.0
    fvad_a_2000: float = 0.0

    timestamp: float = field(default_factory=time.time)


class HeuristicConfig:
    EOT_THRESH   = 0.5
    BOT_A_THRESH = 0.5
    HOLD_THRESH  = 0.5
    VAD_THRESH   = 0.5
    FVAD_THRESH  = 0.9
    BC_THRESH    = 0.7


def apply_heuristic(sig: TurnSignals,
                    cfg: HeuristicConfig = HeuristicConfig()) -> AgentAction:
    
    """
    Agreed heuristics — exact implementation:
 
    1. SL/CT  vad_u > 0.5 AND vad_a > 0.5
                 fvad_u_240 > 0.5 → SL
                 else             → CT
    2. CL     hold_u > 0.5 AND vad_u < 0.5  → CL  (before ST — HOLD wins)
    3. ST     eot_u > 0.5 AND bot_a > 0.5 AND vad_u < 0.5  → ST
    4. BC     vad_u > 0.5 AND bc_u  > 0.5 AND vad_a < 0.5  → BC
    5. CL     default
    """
 
    # 1. Both active — overlap
    if sig.vad_u > cfg.VAD_THRESH and sig.vad_a > cfg.VAD_THRESH:
        if sig.fvad_u_240 > cfg.FVAD_THRESH:
            return AgentAction.SL
        return AgentAction.CT

    # 2. Both silent — mutual silence, decision point
    #    Priority: HOLD first (CL), then EOT+BOT (confident ST),
    #    then ambiguous silence (lean ST, pipeline silence counter guards)
    if sig.vad_u < cfg.VAD_THRESH and sig.vad_a < cfg.VAD_THRESH:
        if sig.eot_u > cfg.EOT_THRESH and sig.bot_a > cfg.BOT_A_THRESH:
            return AgentAction.ST
        if sig.hold_u > cfg.HOLD_THRESH:
            return AgentAction.CL                              # explicit mid-turn pause
        #if sig.eot_u > cfg.EOT_THRESH and sig.bot_a > cfg.BOT_A_THRESH:
        #    return AgentAction.ST                              # confirmed turn end
        return AgentAction.ST                                  # ambiguous → lean ST

    # 3. User silent, agent active — agent already has floor
    if sig.vad_u < cfg.VAD_THRESH and sig.vad_a > cfg.VAD_THRESH:
        return AgentAction.CT

    # 4. User active, agent silent — BC or keep listening
    if sig.vad_u > cfg.VAD_THRESH and sig.vad_a < cfg.VAD_THRESH:
        if sig.bc_u > cfg.BC_THRESH:
            return AgentAction.BC
        return AgentAction.CL


class _DualTurnModel:
    def __init__(self, device: str = "cpu",
                 hf_repo: str = "anyreach-ai/dualturn-qwen2.5-mimi-0.5B"):
        self.device  = device
        self.hf_repo = hf_repo
        self._model  = None
        self._available = False
        self._load_lock = threading.Lock()

    def load(self) -> bool:
        with self._load_lock:
            if self._available:
                return True
            try:
                from transformers import AutoModel
                self._model = AutoModel.from_pretrained(
                    self.hf_repo, trust_remote_code=True).eval()
                if self.device != "cpu":
                    self._model = self._model.to(self.device)
                self._available = True
                print(f"[DualTurn] Model loaded ✓  ({self.hf_repo} on {self.device})")
                return True
            except Exception as exc:
                print(f"[DualTurn] Model unavailable: {exc}")
                print("[DualTurn] All predictions will default to CL")
                return False

    @property
    def available(self) -> bool:
        return self._available

    def infer(self, user_16k: np.ndarray,
              agent_16k: np.ndarray) -> Optional[TurnSignals]:
        if not self._available or self._model is None:
            return None
        import torch
        wav = torch.tensor(
            np.stack([user_16k, agent_16k], axis=0), dtype=torch.float32)
        if self.device != "cpu":
            wav = wav.to(self.device)
        try:
            with torch.no_grad():
                out = self._model(wav, sr=16000)

            def last(t):
                return t[0, -1, :].cpu().float().numpy()

            vad  = last(out.vad_probs)    # [2]
            fvad = last(out.fvad_probs)   # [8]
            eot  = last(out.eot_probs)    # [2]
            bot  = last(out.bot_probs)    # [2]
            hold = last(out.hold_probs)   # [2]
            bc   = last(out.bc_probs)     # [2]

            return TurnSignals(
                action       = AgentAction.CL,
                eot_u        = float(eot[0]),
                hold_u       = float(hold[0]),
                bot_u        = float(bot[0]),
                bc_u         = float(bc[0]),
                vad_u        = float(vad[0]),
                fvad_u_240   = float(fvad[0]),
                fvad_u_480   = float(fvad[1]),
                fvad_u_960   = float(fvad[2]),
                fvad_u_2000  = float(fvad[3]),
                eot_a        = float(eot[1]),
                hold_a       = float(hold[1]),
                bot_a        = float(bot[1]),
                bc_a         = float(bc[1]),
                vad_a        = float(vad[1]),
                fvad_a_240   = float(fvad[4]),
                fvad_a_480   = float(fvad[5]),
                fvad_a_960   = float(fvad[6]),
                fvad_a_2000  = float(fvad[7]),
                timestamp    = time.time(),
            )
        except Exception as exc:
            logger.warning("[DualTurn] Inference error: %s", exc, exc_info=True)
            return None


class DualTurnPredictor:
    """
    Streaming predictor. Replaces VAP TCP socket.

    push(user_chunk_16k, agent_chunk_16k)  — every 10ms
    get_action(timeout)                     — blocks up to timeout, returns TurnSignals
    """
    INPUT_SR     = 16000
    CONTEXT_SAMP = INPUT_SR * 5
    STRIDE_SAMP  = int(0.240 * INPUT_SR)   # 3840 samples = 240ms

    def __init__(
        self,
        device:    str = "cpu",
        on_action: Optional[Callable[[TurnSignals], None]] = None,
        heuristic: HeuristicConfig = HeuristicConfig(),
        hf_repo:   str = "anyreach-ai/dualturn-qwen2.5-mimi-0.5B",
    ):
        self.device    = device
        self.on_action = on_action
        self.heuristic = heuristic

        self._user_ctx  = deque(maxlen=self.CONTEXT_SAMP)
        self._agent_ctx = deque(maxlen=self.CONTEXT_SAMP)
        self._user_ctx.extend(np.zeros(self.CONTEXT_SAMP, dtype=np.float32))
        self._agent_ctx.extend(np.zeros(self.CONTEXT_SAMP, dtype=np.float32))

        self._samples_since_infer = 0
        self._ctx_lock = threading.Lock()

        self._infer_queue:  queue.Queue = queue.Queue(maxsize=4)
        self._action_queue: queue.Queue = queue.Queue(maxsize=64)

        self._model   = _DualTurnModel(device=device, hf_repo=hf_repo)
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest: Optional[TurnSignals] = None
        self._latest_lock = threading.Lock()

    def start(self):
        self._running = True
        self._model.load()
        self._thread = threading.Thread(
            target=self._infer_loop, daemon=True, name="DualTurnInfer")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def push(self, user_chunk: np.ndarray, agent_chunk: np.ndarray):
        n = len(user_chunk)
        with self._ctx_lock:
            self._user_ctx.extend(user_chunk.astype(np.float32))
            self._agent_ctx.extend(agent_chunk.astype(np.float32))
            self._samples_since_infer += n
            if self._samples_since_infer >= self.STRIDE_SAMP:
                self._samples_since_infer = 0
                user_snap  = np.array(self._user_ctx,  dtype=np.float32)
                agent_snap = np.array(self._agent_ctx, dtype=np.float32)
                try:
                    self._infer_queue.put_nowait((user_snap, agent_snap))
                except queue.Full:
                    pass

    def get_action(self, timeout: float = 0.12) -> Optional[TurnSignals]:
        try:
            return self._action_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def latest(self) -> Optional[TurnSignals]:
        with self._latest_lock:
            return self._latest

    def _infer_loop(self):
        while self._running:
            try:
                user_16k, agent_16k = self._infer_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            sig = self._model.infer(user_16k, agent_16k)
            if sig is None:
                sig = TurnSignals(action=AgentAction.CL, timestamp=time.time())

            sig.action = apply_heuristic(sig, self.heuristic)

            with self._latest_lock:
                self._latest = sig

            try:
                self._action_queue.put_nowait(sig)
            except queue.Full:
                try:
                    self._action_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._action_queue.put_nowait(sig)
                except queue.Full:
                    pass

            if self.on_action:
                try:
                    self.on_action(sig)
                except Exception as cb_exc:
                    logger.warning("[DualTurn] on_action error: %s", cb_exc)