<#
.SYNOPSIS
    Pushes V2.2 offline ONNX models and tokenizer to a connected Android device
    for real-device testing of T5Gemma-2-270m INT4 inference.

.DESCRIPTION
    Pushes `encoder_model_quantized.onnx` (75.0 MB), `decoder_model_quantized.onnx`
    (78.3 MB), and `tokenizer.json` (0.5 MB) from
    `cantonese_converter_research/v2_training/exports/v2_2_release/` to the
    app's Android external files directory:
    `/sdcard/Android/data/com.cantonese.transliteration.cantonese_transliteration_app/files/models/v2_2/`

    Use `-Internal` (debug builds only) to copy into the app's private
    `files/models/v2_2/` directory via `adb shell run-as`.
#>
[CmdletBinding()]
param(
    [string]$PackageId = "com.cantonese.transliteration.cantonese_transliteration_app",
    [string]$ReleaseDir = "",
    [switch]$Internal
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ReleaseDir)) {
    $ReleaseDir = Join-Path $RepoRoot "cantonese_converter_research\v2_training\exports\v2_2_release"
}

$RequiredFiles = @(
    "encoder_model_quantized.onnx",
    "decoder_model_quantized.onnx",
    "tokenizer.json"
)

if (-not (Get-Command adb -ErrorAction SilentlyContinue)) {
    Write-Error "adb was not found on PATH. Install Android SDK Platform-Tools and ensure adb is on PATH."
}

foreach ($fileName in $RequiredFiles) {
    $fullPath = Join-Path $ReleaseDir $fileName
    if (-not (Test-Path $fullPath)) {
        Write-Error "Missing required V2.2 release file: $fullPath"
    }
}

$adbDevices = & adb devices
$onlineDevices = $adbDevices | Select-String -Pattern "\tdevice$"
if (-not $onlineDevices) {
    Write-Error "No authorized Android device detected. Connect a device with USB debugging enabled and verify via 'adb devices'."
}

$ExternalDest = "/sdcard/Android/data/$PackageId/files/models/v2_2"
Write-Host "Ensuring target directory exists: $ExternalDest"
& adb shell "mkdir -p '$ExternalDest'"

foreach ($fileName in $RequiredFiles) {
    $srcPath = Join-Path $ReleaseDir $fileName
    $sizeMb = [Math]::Round((Get-Item $srcPath).Length / 1MB, 2)
    Write-Host "Pushing $fileName ($sizeMb MB)..."
    & adb push "$srcPath" "$ExternalDest/$fileName"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "adb push failed for $fileName"
    }
}

if ($Internal) {
    $InternalDest = "files/models/v2_2"
    Write-Host "Copying into internal app support directory via run-as ($PackageId)..."
    & adb shell "run-as $PackageId mkdir -p '$InternalDest'"
    foreach ($fileName in $RequiredFiles) {
        & adb shell "run-as $PackageId cp '$ExternalDest/$fileName' '$InternalDest/$fileName'"
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Failed to copy $fileName via run-as (is the debug APK installed?)"
        }
    }
    Write-Host "Internal directory contents:"
    & adb shell "run-as $PackageId ls -lh '$InternalDest'"
} else {
    Write-Host "Device directory contents:"
    & adb shell "ls -lh '$ExternalDest'"
}

Write-Host ""
Write-Host "V2.2 model files pushed successfully."
Write-Host "Restart the app, then observe L2 ONNX latency logs with:"
Write-Host "  adb logcat -s flutter | Select-String 'L2-ONNX'"
