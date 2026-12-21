# Tesseract OCR Installation Guide for Windows (Arabic Support)
================================================================

This guide explains how to install Tesseract OCR with Arabic language support on Windows.

## Step 1: Download the Windows Installer
Download the official 64-bit Windows binary installer provided by UB Mannheim:
- URL: https://github.com/UB-Mannheim/tesseract/wiki
- Direct Link: `https://digi.bib.uni-mannheim.de/tesseract/tesseract-ocr-w64-setup-5.5.0.20241111.exe`

## Step 2: Run the Installer with Arabic Language Data
1. Launch the installer (`tesseract-ocr-w64-setup-....exe`).
2. Follow the setup wizard until you reach the **Choose Components** screen.
3. Expand **Additional language data (download)**.
4. Check **Arabic** (`ara`).
5. Complete the installation (default path is `C:\Program Files\Tesseract-OCR`).

## Step 3: Verify Installation
Open PowerShell and verify:
```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```
You should see:
```
List of installed languages (2):
ara
eng
```

## Step 4: ArabicDoc Intelligence Auto-Detection
The application automatically checks standard paths:
- `C:\Program Files\Tesseract-OCR\tesseract.exe`
- `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
- `~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe`

If you installed Tesseract in a custom location, you can update `TESSERACT_CMD_CANDIDATES` in `config/settings.py`.
