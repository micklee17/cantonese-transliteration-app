---
title: Cantonese Transliteration API
sdk: docker
app_port: 7860
---

# Cantonese Transliteration API

Lightweight FastAPI inference endpoint serving [`micklee17/t5gemma-2-270m-hk-cantonese`](https://huggingface.co/micklee17/t5gemma-2-270m-hk-cantonese) (INT4 quantized ONNX) for Mandarin / written Chinese → colloquial Hong Kong Cantonese rewriting.

- `GET /health`
- `POST /api/rewrite` with `{"text": "..."}`
