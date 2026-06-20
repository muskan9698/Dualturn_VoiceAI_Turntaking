# DualTurn: Implementation to predict turn-taking in Voice AI calls

[Paper (arXiv)](https://arxiv.org/abs/2603.08216) | [Checkpoints (HuggingFace)](https://huggingface.co/anyreach-ai/dualturn-qwen2.5-mimi-0.5B)

# DualTurn for Voice AI Turn-Taking

This repo is a fork of [DualTurn](https://github.com/anyreachai/dualturn) with an added voice AI
pipeline integration — wiring DualTurn's turn-taking prediction into a full ASR → LLM → TTS voice
agent.

> Part of a larger project: [Turn-Taking in Voice AI Calls](https://github.com/muskan9698/Voice-AI-Turn-Taking-Implementation)
> See the [VAP-Realtime side of this comparison here](https://github.com/muskan9698/VAP-Realtime_VoiceAI_Turntaking).

## What is DualTurn

[DualTurn](https://github.com/anyreachai/dualturn) is a turn-taking prediction model that processes
dual-channel audio (agent + user) and predicts six signals per channel — EOT, HOLD, BOT, BC, VAD,
FVAD — at 240ms intervals. These map to five possible agent actions, including native backchannel
detection, without needing separate heuristic systems bolted on top.

## What's added in this fork

ASR-LLM-TTS +dualturn turn taking action predictions

## Setup

```bash
git clone https://github.com/muskan9698/Dualturn_VoiceAI_Turntaking.git
cd Dualturn_VoiceAI_Turntaking
pip install -r requirements.txt
```

This reuses the same Python environment and ASR/TTS/LLM dependencies (Kokoro, faster-whisper,
Ollama) set up for the VAP-Realtime side of this comparison — see the
[VAP-Realtime repo's setup instructions](https://github.com/muskan9698/vap-realtime-turntaking)
if you're starting fresh.

### Download the pretrained checkpoint

The model checkpoint is not bundled in this repo. Download it from HuggingFace:
```bash
huggingface-cli download anyreach-ai/dualturn-qwen2.5-mimi-0.5B
```

## Speeding up the LLM (optional, if you have a GPU)

DualTurn's inference loop calls into a local LLM via Ollama. To make sure Ollama uses the GPU:

**Terminal 1:**
```bash
set OLLAMA_NUM_GPU=99
ollama serve
```

**Terminal 2:**
```bash
ollama run phi3:mini
```

## Running

With Ollama running in the background (terminals above), run the pipeline:
```bash
python pipeline.py
```

## Acknowledgments

This repo builds on:

Shangeth Rajaa. *DualTurn: Learning Turn-Taking from Dual-Channel Generative Speech Pretraining.*
Submitted to Interspeech 2026. [arXiv:2603.08216](https://arxiv.org/abs/2603.08216)

## License

The original DualTurn code in this repo remains under the MIT License (see `LICENSE`). New files
added in this fork are also released under the Apache2.0 License in https://github.com/muskan9698/Voice-AI-Turn-Taking-Implementation.git

---

*Voice AI pipeline integration by Muskan Rathore*
