# Natively — Nemotron Whisper STT

A local speech-to-text plugin for the Natively app, delivered through the extension host's `stt` capability. It transcribes audio on-device using NVIDIA's Nemotron Streamless ASR ONNX encoder — no network calls needed after model download.

## What it is

- **Type:** `stt`
- **Id:** `nemotron-stt`
- **Version:** 0.1.0
- **Requires Natively:** `>=3.3.1`
- **Permissions:** `filesystem.models`
- **Entrypoint:** `dist/index.js`

## Install

Settings → Plugins → **Install from folder**, select this plugin folder. Natively reads `extension.json`, registers the plugin, and downloads the model artifact listed below on first use.

## Configuration

From the plugin manifest (`extension.json`), the config block defines:

| Key | Default | Meaning |
| --- | --- | --- |
| `langId` | `0` | Language identifier for decoding |
| `sampleRate` | `16000` | Expected audio sample rate (Hz) |
| `executionProviders` | `["dml", "cpu"]` | ONNX Runtime execution providers, in order of preference |

## Model & license

Downloads one model artifact from Hugging Face:

- **Key:** `nemotron-3b-asr-rnnt-onnx`
- **Repo:** `nvidia/Nemotron-Streamless-ASR` → `encoder.onnx`
- **Approx size:** 3.8 GB
- **License:** `CC-BY-4.0` — [LICENSE](https://huggingface.co/nvidia/Nemotron-Streamless-ASR/resolve/main/LICENSE)
- **Redistributable:** yes
- **Commercial use:** allowed