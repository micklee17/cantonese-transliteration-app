# Optional Cloud Inference Backend

FastAPI service wrapping:
- `micklee17/t5gemma-2-270m-hk-cantonese` (INT4 ONNX Runtime, CPU)
- `RapidOCR` (PP-OCRv4 Chinese ONNX)

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```

## Deploy (Docker / HF Space / Modal / Cloud Run)
```bash
docker build -t cantonese-api .
docker run -p 7860:7860 -e ALLOWED_ORIGINS=https://micklee17.github.io cantonese-api
```
