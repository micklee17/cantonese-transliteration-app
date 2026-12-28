# iOS（Apple）建置與部署指南 — 粵語音譯 App (V2.3)

本文件整理從 Windows 專案移至 macOS / Xcode 建置 iOS 版本的完整操作步驟、相依相容性核查結果與離線 V2.2 模型（`MatMulNBits`）部署驗證流程。

---

## 1. 已前置完成的跨平台配置總覽

| 項目 | 檔案 | 已完成內容 |
| :--- | :--- | :--- |
| iOS 最低部署版本 | `ios/Podfile`、`ios/Runner.xcodeproj/project.pbxproj` | 統一設為 **iOS 16.0**（符合 `flutter_onnxruntime 1.10.0` 要求） |
| 權限與檔案共享 | `ios/Runner/Info.plist` | 已設定 `CFBundleDisplayName`（粵語音譯）、`NSCameraUsageDescription`、`NSPhotoLibraryUsageDescription`、`UIFileSharingEnabled`、`LSSupportsOpeningDocumentsInPlace` |
| 相機與 OCR 串流格式 | `lib/ui/screens/camera_scan_screen.dart`、`lib/services/ocr_service.dart` | Android 使用 `nv21`（含 3-plane YUV420 回退），iOS 使用 `bgra8888` 並直接使用 `camera_avfoundation` 正向座標避免 90° 軸交換錯誤 |
| 離線模型目錄管理 | `lib/services/local_model_manager.dart` | iOS 僅讀取 `ApplicationSupportDirectory/models/v2_2/` 與 `ApplicationDocumentsDirectory/models/v2_2/`，絕不呼叫 Android 專屬的 `getExternalStorageDirectory()` |
| 廣東話 TTS 音訊會話 | `lib/services/tts_service.dart` | iOS 啟用 `setSharedInstance(true)` 與 `AVAudioSessionCategory.playback`（搭配 `spokenAudio` + `duckOthers`），確保靜音鍵開啟或音訊焦點切換時仍可正常播放 `zh-HK` 廣東話語音 |

---

## 2. iOS 原生相依與 `MatMulNBits` 相容性核查

### 2.1 `flutter_onnxruntime: ^1.10.0`（V2.2 離線口語改寫模型）
- **實測 Podspec 版本**：`onnxruntime-objc` **`1.28.0`**（最低部署版本 iOS `16.0`，C++ 標準 `c++17`）。
- **`MatMulNBits` 算子支援**：ONNX Runtime 自 1.17+ 起支援 `com.microsoft:MatMulNBits`（4-bit 權重量化矩陣乘法），`1.28.0` 原生完整支援，且包含 Apple Silicon / ARM64 的 KleidiAI 記憶體最佳化修復。
- **提醒**：在 Apple 裝置（實機 `arm64`）上會以完整 ARM64 執行；iOS Simulator（Apple Silicon）亦支援，但效能以實機為準。

### 2.2 `google_mlkit_text_recognition: ^1.0.3`（離線中文 OCR）
- **重要相容性說明**：
  - `google_mlkit_text_recognition 1.0.3` 在 iOS 預設透過 SwiftPM 引入 `MLKitTextRecognition`（僅含 Latin 模組）；其 Swift 插件程式碼已內建 `#if canImport(MLKitTextRecognitionChinese)` 條件編譯分支。
  - 若需要 iOS 原生**離線中文辨識**，建議於 Mac 上切換為 CocoaPods 模式（或於 Xcode 加入 `MLKitTextRecognitionChinese` 模組）：
    ```bash
    flutter config --no-enable-swift-package-manager
    ```
    接著使用本專案已預置 `pod 'GoogleMLKit/TextRecognitionChinese'` 的 `ios/Podfile` 執行 `pod install`。
  - 若維持 SwiftPM 模式，需依插件文件於 Xcode **Runner > Build Settings > Other Linker Flags (`OTHER_LDFLAGS`)** 加入 `-ObjC`，並確認加入中文 OCR 資源套件（否則僅能辨識拉丁字母，不會崩潰但無法辨識漢字）。

---

## 3. macOS 端建置步驟

### 前置環境需求
- macOS（建議 Apple Silicon）
- **Xcode 16+**（含 Command Line Tools：`xcode-select --install`）
- **Flutter SDK**（與專案 `pubspec.yaml` SDK 範圍相容）
- **CocoaPods**：`brew install cocoapods`（或 `sudo gem install cocoapods`）

### Step 1：安裝 Dart 相依並產生 iOS 建置設定
```bash
cd /path/to/cantonese_transliteration_app
flutter clean
flutter pub get
```

### Step 2：安裝 iOS CocoaPods 相依
建議先關閉 SwiftPM 以讓 `ios/Podfile` 中的 `GoogleMLKit/TextRecognitionChinese` 生效：
```bash
flutter config --no-enable-swift-package-manager
cd ios
pod repo update
pod install
cd ..
```

> 若在 Apple Silicon Mac 上 `pod install` 出現架構相關提示，請確認使用 Homebrew 版的 arm64 CocoaPods，不需要加 `arch -x86_64`。

### Step 3：Xcode Signing 與能力設定
1. 開啟工作區（**務必開 `.xcworkspace`，不要開 `.xcodeproj`**）：
   ```bash
   open ios/Runner.xcworkspace
   ```
2. 點選左側 `Runner` 專案 → Target `Runner` → **Signing & Capabilities**：
   - 勾選 **Automatically manage signing**。
   - 選擇你的 Apple Developer **Team**。
   - 若 Bundle Identifier 衝突，可將 `com.cantonese.transliteration.cantoneseTransliterationApp` 改為專屬 ID。
3. 確認 **General > Minimum Deployments** 為 **iOS 16.0**。
4. 確認 **Build Settings > Other Linker Flags (`OTHER_LDFLAGS`)** 包含 `$(inherited)` 與 `-ObjC`。

### Step 4：實機建置與執行
連接 iPhone（已開啟「開發者模式」並信任此 Mac）後執行：
```bash
flutter devices
flutter run --release -d <your-iphone-device-id>
```
或直接於 Xcode 中選擇已連接的 iPhone 按 **Run (⌘R)**。

---

## 4. 放入 V2.2 離線模型檔並驗證 `MatMulNBits`

V2.2 離線神經網路口語轉換模型需要以下 3 個檔案放入 `models/v2_2/` 目錄：
- `encoder_model_quantized.onnx`
- `decoder_model_quantized.onnx`
- `tokenizer.json`

### 方法 A：透過 macOS Finder「檔案共享」（最簡單，推薦）
因 `ios/Runner/Info.plist` 已啟用 `UIFileSharingEnabled` 與 `LSSupportsOpeningDocumentsInPlace`，`LocalModelManager` 會自動掃描 `Documents/models/v2_2/`：
1. 用 USB 連接 iPhone 至 Mac，開啟 **Finder** → 左側選取你的 iPhone → 切換至 **「檔案 (Files)」** 分頁。
2. 展開 **「粵語音譯」** App。
3. 在本機建立 `models/v2_2/` 資料夾並放入上述 3 個檔案，將整個 `models` 資料夾拖曳至「粵語音譯」下。
4. 完全關閉並重新開啟 App。

### 方法 B：透過 Xcode App Container 放入
1. 於 Xcode 選單開啟 **Window > Devices and Simulators**。
2. 選取已連接的 iPhone → 在 **Installed Apps** 選取 **粵語音譯** → 點擊齒輪圖示 → **Download Container...**。
3. 在下載的 `.xcappdata` 上按右鍵 → **顯示套件內容** → 進入 `AppData/Documents/`（或 `AppData/Library/Application Support/`）。
4. 建立 `models/v2_2/` 並放入上述 3 個檔案。
5. 回到 Devices and Simulators → 點擊齒輪圖示 → **Replace Container...** 寫回手機。

### 驗證 `MatMulNBits` 與離線推論成功
1. 重新開啟 App 並查看 Xcode Console（或 `flutter logs`）：
   - 預期出現：`[L2-ONNX] Detected V2.2 model files in ios_documents: ...`（或 `app_support`）。
   - 若沒有任何 `MatMulNBits` / `Unsupported operator` 錯誤，且「粵語口語」開關旁出現**綠色就緒圓點**，代表 ONNX Runtime 1.28.0 已成功載入量化模型。
2. 在輸入框輸入未收錄於快取的書面語長句（例如：`今天下班以后我们去吃点心吧`），短暫顯示微小進度圈後應自動轉為自然粵語口語並即時更新普拼擬音。
3. 切換至「掃描」分頁：
   - 首次會跳出系統相機權限對話框，允許後應正常顯示全螢幕取景與即時中文 OCR 疊加擬音。
   - 按快門可定格辨識，點擊字句或喇叭圖示可於靜音鍵開啟狀態下仍清晰播放 `zh-HK` 廣東話發音。
