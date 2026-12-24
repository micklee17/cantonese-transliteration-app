<#
.SYNOPSIS
    Builds a single standalone arm64-v8a Release APK with the V2.2 offline ONNX
    models and tokenizer bundled inside, then cleanly restores pubspec.yaml
    and removes staged temporary model assets.
#>
[CmdletBinding()]
param(
    [string]$FlutterBat = "C:\Users\Mick\flutter\bin\flutter.bat",
    [string]$ReleaseDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ReleaseDir)) {
    $ReleaseDir = Join-Path $RepoRoot "cantonese_converter_research\v2_training\exports\v2_2_release"
}

if (-not (Test-Path $FlutterBat)) {
    Write-Error "Flutter executable not found at: $FlutterBat"
}

$RequiredFiles = @(
    "encoder_model_quantized.onnx",
    "decoder_model_quantized.onnx",
    "tokenizer.json"
)

foreach ($fileName in $RequiredFiles) {
    $srcPath = Join-Path $ReleaseDir $fileName
    if (-not (Test-Path $srcPath)) {
        Write-Error "Missing V2.2 release file: $srcPath"
    }
}

$PubspecPath = Join-Path $RepoRoot "pubspec.yaml"
$OriginalPubspecBytes = [System.IO.File]::ReadAllBytes($PubspecPath)
$OriginalPubspecText = [System.Text.Encoding]::UTF8.GetString($OriginalPubspecBytes)

$AssetsModelsRoot = Join-Path $RepoRoot "assets\models"
$AssetsModelDir = Join-Path $AssetsModelsRoot "v2_2"
$AnchorLine = "    - assets/data/LICENSE_TOJYUTPING.txt"
if (-not $OriginalPubspecText.Contains($AnchorLine)) {
    Write-Error "Could not locate asset anchor '$AnchorLine' in pubspec.yaml"
}

$ExtraAssetLines = @(
    $AnchorLine
    "    - assets/models/v2_2/encoder_model_quantized.onnx"
    "    - assets/models/v2_2/decoder_model_quantized.onnx"
    "    - assets/models/v2_2/tokenizer.json"
) -join "`r`n"

$PatchedPubspecText = $OriginalPubspecText.Replace($AnchorLine, $ExtraAssetLines)

$BuildSucceeded = $false
$OutputApk = Join-Path $RepoRoot "build\release_packages\cantonese_transliteration_v2_3_arm64.apk"

Push-Location $RepoRoot
try {
    New-Item -ItemType Directory -Force -Path $AssetsModelDir | Out-Null
    foreach ($fileName in $RequiredFiles) {
        $srcPath = Join-Path $ReleaseDir $fileName
        $dstPath = Join-Path $AssetsModelDir $fileName
        Write-Host "Staging $fileName into assets/models/v2_2/..."
        Copy-Item -LiteralPath $srcPath -Destination $dstPath -Force
    }

    Write-Host "Temporarily registering bundled model assets in pubspec.yaml..."
    [System.IO.File]::WriteAllText(
        $PubspecPath,
        $PatchedPubspecText,
        (New-Object System.Text.UTF8Encoding($false))
    )

    Write-Host "Building standalone Release APK (android-arm64)..."
    & $FlutterBat build apk --release --target-platform android-arm64
    if ($LASTEXITCODE -ne 0) {
        throw "flutter build apk failed with exit code $LASTEXITCODE"
    }

    $BuiltApk = Join-Path $RepoRoot "build\app\outputs\flutter-apk\app-release.apk"
    if (-not (Test-Path $BuiltApk)) {
        throw "Expected release APK was not generated at: $BuiltApk"
    }

    $OutDir = Split-Path -Parent $OutputApk
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    Copy-Item -LiteralPath $BuiltApk -Destination $OutputApk -Force
    $BuildSucceeded = $true
}
finally {
    Write-Host "Restoring original pubspec.yaml and removing staged assets/models/..."
    [System.IO.File]::WriteAllBytes($PubspecPath, $OriginalPubspecBytes)
    if (Test-Path $AssetsModelsRoot) {
        Remove-Item -LiteralPath $AssetsModelsRoot -Recurse -Force
    }
    Pop-Location
}

if ($BuildSucceeded) {
    $ApkBytes = (Get-Item $OutputApk).Length
    $ApkMb = [Math]::Round($ApkBytes / 1MB, 2)
    Write-Host ""
    Write-Host "Standalone APK built successfully:"
    Write-Host "  Path : $OutputApk"
    Write-Host "  Size : $ApkMb MB ($ApkBytes bytes)"
}
