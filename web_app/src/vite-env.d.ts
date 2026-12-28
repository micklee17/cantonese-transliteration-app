/// <reference types="vite/client" />
/// <reference types="vitest/config" />

interface ImportMetaEnv {
  readonly VITE_BASE_PATH?: string;
  readonly VITE_TELEMETRY_URL?: string;
  readonly VITE_MODEL_REPO?: string;
  readonly VITE_OCR_BASE_URL?: string;
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
