# 粵語音譯 App (Cantonese Transliteration App) — MVP

一款純離線、類似 Google Translate 的 Flutter 粵語發音輔助工具，專注於在繁／簡中文字上方即時標註**「普通話拼音擬音的粵語發音」**（Mandarin Pinyin for Cantonese），讓熟悉普通話拼音但未學過粵拼的用戶也能輕鬆讀出粵語（例如在香港茶餐廳掃描菜單點餐）。

- 「聽完的人 請你扮傻」 → `ting yun di yan cing nei ban so`
- 「乾炒牛河」 → `gon cao ngao ho`
- 「凍檸茶」 → `dong ning ca`
- 「鮮蝦雲吞麵」 → `sin ha wan tan min`

## 核心功能 (MVP)

1. **文字輸入模式（「輸入」）**
   - 支援繁／簡中文即時逐字對齊標註（Ruby Text 排版）。
   - 內建常見點餐快捷詞彙、剪貼簿貼上、一鍵複製（原文＋擬音 或 僅擬音）。
   - 支援點擊單個詞組或整句播放系統廣東話發音（`zh-HK`），並可切換語速（慢速／標準／較快）。
2. **相機掃描模式（「掃描」）**
   - 使用 Google ML Kit 端側離線中文 OCR（`TextRecognitionScript.chinese`）即時辨識中文菜單／看板。
   - 在相機畫面文字位置上方即時疊加普拼擬粵音標籤。
   - 支援**定格拍照辨識**、閃光燈切換、點擊畫面標籤或底部列表播放粵語發音、複製，以及一鍵送至輸入頁精讀。
3. **純本地兩段式轉換引擎（零網路依賴、毫秒級延遲）**
   - **Stage 1 — 中文 → 粵拼 (G2P)**：基於 `CanCLID/ToJyutping`（BSD 2-Clause）完整詞組 Trie（`assets/data/trie.txt`）＋香港餐飲／多音字校正詞表（`assets/data/phrase_overrides.json`），使用最長匹配（Maximum Forward Matching）處理繁簡中文與多音字（如 `乾炒牛河` `gon1` vs `乾坤` `kin4`、`行街` `haang4` vs `銀行` `hong4`）。
   - **Stage 2 — 粵拼 → 普拼擬音**：靜態 JSON 映射表（`assets/data/jyutping_to_mandarin_pinyin.json`），涵蓋 **745 個**合法無調粵語音節，統一處理入聲韻尾 `-p/-t/-k` 弱化（如 `bat` → `ba`、`sat` → `sa`、`dik` → `di`）。

## 專案結構與 V2 擴展預留

```text
lib/
├── main.dart                                 # 應用入口與 Material 3 主題
├── core/
│   ├── models/
│   │   ├── transliteration_mode.dart         # 已預留 TransliterationMode.jyutping（V2 切換標準粵拼）
│   │   ├── transliteration_token.dart        # 逐字資料結構（同時保留 jyutping 與 mandarinPinyin）
│   │   └── transliteration_result.dart       # 完整轉換結果與複製格式化
│   └── engine/
│       ├── text_preprocessor.dart            # V2 預留介面（未來可接入 LLM 書面語→粵語口語改寫）
│       ├── jyutping_codec.dart               # ToJyutping 緊湊整數編碼解碼器
│       ├── g2p_trie.dart                     # 本地詞組級 Trie + 最長匹配 G2P
│       ├── syllable_mapper.dart              # 粵拼 → 普拼擬音靜態 JSON 映射器
│       └── transliteration_pipeline.dart     # 解耦管線：Preprocessor -> G2P -> SyllableMapper
├── services/
│   ├── engine_loader.dart                    # 背景 Isolate 載入本地詞庫，啟動零卡頓
│   ├── tts_service.dart                      # flutter_tts 廣東話 (zh-HK) 語音服務
│   └── ocr_service.dart                      # 抽象 CantoneseOcrService + Android ML Kit 中文離線實作
└── ui/
    ├── home_shell.dart                       # 頂部「輸入 / 掃描」雙模式切換
    ├── screens/
    │   ├── text_input_screen.dart            # 文字輸入與逐字 Ruby 顯示頁
    │   └── camera_scan_screen.dart           # 相機即時掃描／定格辨識與列表頁
    └── widgets/
        ├── ruby_text_view.dart               # 逐字對齊 Ruby 排版元件
        └── ocr_overlay_layer.dart            # 影像座標映射與 AR 擬音疊加層
```

## 啟動、測試與編譯說明

### 1. 執行靜態分析與單元／元件測試
```bash
flutter analyze
flutter test
```

### 2. 編譯 Android Debug APK
```bash
flutter build apk --debug
```
編譯完成的 APK 位於：
`build/app/outputs/flutter-apk/app-debug.apk`

### 3. 安裝與在實機上執行
連接已啟用 USB 偵錯的 Android 手機後執行：
```bash
flutter run
```
或直接透過 `adb install build/app/outputs/flutter-apk/app-debug.apk` 安裝。

> **語音提示**：若手機尚未安裝廣東話語音包，請於 Android「設定 → 系統 → 語言與輸入設定 → 文字轉語音輸出（Google 語音服務）」下載 **中文（香港）** 離線語音數據。
