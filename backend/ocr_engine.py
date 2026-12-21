"""
ArabicDoc Intelligence - Arabic OCR Engine (PDF Scanned Pages & Uploaded Images)
=================================================================================
Dual-Engine Arabic OCR architecture with OpenCV + Pillow preprocessing:
  1. Tesseract OCR (pytesseract with project 'tessdata/ara.traineddata', LSTM --oem 1)
  2. Windows Native OCR (Windows.Media.Ocr via winocr with 'ar-SA') fallback

Image Preprocessing Pipeline for Uploaded Images (PNG, JPG, JPEG, WEBP, BMP, TIFF):
  - EXIF auto-orientation & alpha-to-white compositing
  - Smart bicubic/LANCZOS upscaling for low-resolution images
  - Grayscale conversion & gentle Non-Local Means denoising
  - CLAHE local contrast enhancement + mild sharpening
  - Adaptive Gaussian thresholding pass for faint / photographed Arabic documents
  - White border padding for accurate Arabic edge-character recognition
  - Multi-pass Arabic linguistic quality scoring preserving clean RTL reading order & line breaks
"""

import os
import re
import shutil
import asyncio
import logging
import concurrent.futures
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter

import pytesseract
from config.settings import (
    TESSERACT_CMD_CANDIDATES,
    DEFAULT_OCR_LANG,
    FALLBACK_OCR_LANG,
    WINOCR_LANG,
    OCR_ENGINE_PREFERRED
)
from utils.arabic_utils import (
    clean_arabic_text,
    count_arabic_characters,
    arabic_character_ratio
)

logger = logging.getLogger(__name__)

# Check OpenCV availability (preferred for CLAHE, denoising, and adaptive thresholding)
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

# Check Windows Native OCR availability
try:
    import winocr
    HAS_WINOCR = True
except ImportError:
    winocr = None
    HAS_WINOCR = False


class ArabicOCREngine:
    """Manages Arabic OCR preprocessing and extraction for scanned PDFs and uploaded images."""

    def __init__(
        self,
        custom_tesseract_cmd: Optional[str] = None,
        preferred_engine: str = OCR_ENGINE_PREFERRED
    ):
        self.preferred_engine = preferred_engine
        self.tesseract_cmd = self._resolve_tesseract_cmd(custom_tesseract_cmd)
        self.tessdata_dir = None
        self.has_tesseract = False
        self.has_tesseract_arabic = False
        self.has_winocr = HAS_WINOCR
        self.has_winocr_arabic = False
        self.active_engine = "none"
        self.status_message = ""

        self._initialize_environment()

    def _resolve_tesseract_cmd(self, custom_cmd: Optional[str]) -> Optional[str]:
        """Find the Tesseract executable path on the system."""
        if custom_cmd and os.path.isfile(custom_cmd):
            return custom_cmd

        for candidate in TESSERACT_CMD_CANDIDATES:
            if candidate == "tesseract":
                which_path = shutil.which("tesseract")
                if which_path:
                    return which_path
            elif os.path.isfile(candidate):
                return candidate

        return None

    def _initialize_environment(self) -> None:
        """Inspect and initialize Tesseract ('ara') and Windows Native OCR ('ar-SA')."""
        from config.settings import BASE_DIR
        project_tessdata = BASE_DIR / "tessdata"
        if project_tessdata.exists() and (project_tessdata / "ara.traineddata").exists():
            self.tessdata_dir = str(project_tessdata.resolve())
            os.environ["TESSDATA_PREFIX"] = self.tessdata_dir
            logger.info(f"Using project tessdata directory: {self.tessdata_dir}")

        # 1. Test Tesseract availability
        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            try:
                cfg = f"--tessdata-dir {self.tessdata_dir}" if self.tessdata_dir else ""
                installed_langs = pytesseract.get_languages(config=cfg)
                self.has_tesseract = True
                self.has_tesseract_arabic = ("ara" in installed_langs) or bool(self.tessdata_dir)
            except Exception as e:
                logger.warning(f"Error querying Tesseract: {e}")
                self.has_tesseract = True
                self.has_tesseract_arabic = bool(self.tessdata_dir)

        # 2. Test WinOCR availability
        if self.has_winocr:
            try:
                available_langs = [
                    x.language_tag.lower()
                    for x in winocr.OcrEngine.available_recognizer_languages
                ]
                self.has_winocr_arabic = any(l.startswith("ar") for l in available_langs)
            except Exception as e:
                logger.warning(f"WinOCR probe warning: {e}")
                self.has_winocr_arabic = True
        else:
            self.has_winocr_arabic = False

        # 3. Select active engine (prioritize Tesseract 'ara' for fast, deadlock-free CPU runs)
        if self.preferred_engine == "winocr" and self.has_winocr_arabic:
            self.active_engine = "winocr"
            self.status_message = "Windows Native Arabic OCR ('ar-SA') is active."
        elif self.preferred_engine == "tesseract" and self.has_tesseract_arabic:
            self.active_engine = "tesseract"
            self.status_message = f"Tesseract OCR ('ara') active at: {self.tesseract_cmd}"
        else:
            if self.has_tesseract_arabic:
                self.active_engine = "tesseract"
                self.status_message = f"Tesseract OCR ('ara') active at: {self.tesseract_cmd}"
            elif self.has_winocr_arabic:
                self.active_engine = "winocr"
                self.status_message = "Windows Native Arabic OCR ('ar-SA') active."
            elif self.has_tesseract:
                self.active_engine = "tesseract"
                self.status_message = f"Tesseract found ({self.tesseract_cmd}) but 'ara' pack missing."
            else:
                self.active_engine = "none"
                self.status_message = "No Arabic OCR engine available. Install Tesseract with 'ara'."

        logger.info(f"OCR Initialized: Active Engine = {self.active_engine} | OpenCV = {HAS_CV2} | {self.status_message}")

    @property
    def is_configured(self) -> bool:
        """Return True if at least one Arabic OCR engine is operational."""
        return self.active_engine in ("winocr", "tesseract")

    @property
    def has_arabic_lang(self) -> bool:
        """Return True if active engine has Arabic language support."""
        if self.active_engine == "tesseract":
            return self.has_tesseract_arabic
        if self.active_engine == "winocr":
            return self.has_winocr_arabic
        return False

    def get_status(self) -> Dict[str, Any]:
        """Return comprehensive OCR availability and diagnostic info for the UI."""
        return {
            "is_configured": self.is_configured,
            "has_arabic_lang": self.has_arabic_lang,
            "active_engine": self.active_engine,
            "has_opencv": HAS_CV2,
            "has_winocr": self.has_winocr_arabic,
            "has_tesseract": self.has_tesseract,
            "has_tesseract_arabic": self.has_tesseract_arabic,
            "tesseract_cmd": self.tesseract_cmd or "Not Installed",
            "tessdata_dir": self.tessdata_dir or "System Default",
            "message": self.status_message
        }

    # -------------------------------------------------------------------------
    # Image Normalization & OpenCV / Pillow Preprocessing for Arabic OCR
    # -------------------------------------------------------------------------

    @staticmethod
    def _normalize_pil_image(img: Image.Image) -> Image.Image:
        """
        Normalize raw uploaded image before preprocessing:
        - Apply EXIF orientation so phone photos are upright.
        - Composite transparent RGBA/LA/P images cleanly onto a white background.
        """
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
            white_bg.paste(rgba, mask=rgba.split()[3])
            return white_bg

        if img.mode != "RGB":
            return img.convert("RGB")
        return img

    @staticmethod
    def _upscale_if_needed(img: Image.Image, target_min_side: int = 1200, max_dim: int = 2400) -> Image.Image:
        """
        Lightly upscale low-resolution images so Arabic dots (nuqut) and connected
        ligatures have sufficient pixel height for Tesseract LSTM recognition.
        """
        w, h = img.size
        if w <= 0 or h <= 0:
            return img

        scale = 1.0
        if min(w, h) < target_min_side:
            scale = min(3.0, target_min_side / float(min(w, h)))
        # Ensure we do not exceed max_dim on the long edge
        if max(w, h) * scale > max_dim:
            scale = max(1.0, max_dim / float(max(w, h)))

        if scale > 1.08:
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            return img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return img

    def preprocess_image_for_arabic_ocr(
        self,
        img: Image.Image,
        apply_otsu: bool = False,
        mode: str = "enhanced"
    ) -> Image.Image:
        """
        Preprocess an image for accurate Arabic OCR recognition:
          - EXIF orientation fix & alpha-to-white composite
          - Upscale low-resolution images cleanly
          - Grayscale conversion
          - Gentle denoising (OpenCV Non-Local Means / Pillow MedianFilter)
          - Local contrast enhancement (CLAHE / autocontrast) + mild sharpening
          - Optional adaptive thresholding (`mode="adaptive"`) or Otsu (`apply_otsu=True` / `mode="otsu"`)
          - White border padding to protect edge Arabic characters
        """
        if apply_otsu:
            mode = "otsu"

        norm_rgb = self._normalize_pil_image(img)
        upscaled = self._upscale_if_needed(norm_rgb)

        if HAS_CV2 and cv2 is not None:
            try:
                rgb_arr = np.array(upscaled)
                gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)

                # Auto-invert dark-background screenshots (light Arabic text on dark background)
                if float(np.mean(gray)) < 100.0:
                    gray = cv2.bitwise_not(gray)

                # Gentle denoising preserving thin Arabic dots and ligature strokes
                denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)

                # CLAHE local contrast boost (ideal for photographed / unevenly lit Arabic pages)
                clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
                contrasted = clahe.apply(denoised)

                if mode == "adaptive":
                    # Adaptive Gaussian threshold recovers faint text under uneven shadows
                    out_arr = cv2.adaptiveThreshold(
                        contrasted,
                        255,
                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY,
                        31,
                        11
                    )
                elif mode == "otsu":
                    _, out_arr = cv2.threshold(contrasted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                else:
                    # Enhanced grayscale with mild unsharp mask sharpening
                    blurred = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=1.0)
                    out_arr = cv2.addWeighted(contrasted, 1.35, blurred, -0.35, 0)

                # Add subtle white border padding so Tesseract reads edge lines cleanly
                padded = cv2.copyMakeBorder(out_arr, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
                return Image.fromarray(padded)
            except Exception as e:
                logger.warning(f"OpenCV preprocessing fallback to Pillow: {e}")

        # Pure Pillow + NumPy fallback
        gray_pil = upscaled.convert("L")
        arr_check = np.array(gray_pil)
        if float(np.mean(arr_check)) < 100.0:
            gray_pil = ImageOps.invert(gray_pil)

        gray_pil = ImageOps.autocontrast(gray_pil, cutoff=1)
        gray_pil = gray_pil.filter(ImageFilter.MedianFilter(size=3))
        gray_pil = ImageEnhance.Contrast(gray_pil).enhance(1.6)
        gray_pil = ImageEnhance.Sharpness(gray_pil).enhance(1.4)

        if mode in ("otsu", "adaptive"):
            arr = np.array(gray_pil)
            thresh = int(np.clip(np.mean(arr) - 12, 80, 200))
            bin_arr = (arr > thresh).astype(np.uint8) * 255
            gray_pil = Image.fromarray(bin_arr)

        return ImageOps.expand(gray_pil, border=24, fill=255)

    # -------------------------------------------------------------------------
    # Arabic OCR Quality Scoring & RTL Preservation
    # -------------------------------------------------------------------------

    @staticmethod
    def _score_arabic_ocr_output(text: str) -> float:
        """
        Score an OCR text candidate so multi-pass OCR picks the cleanest, most
        readable Arabic output (rewarding genuine Arabic words, penalizing noise).
        """
        if not text or not text.strip():
            return 0.0

        ar_chars = count_arabic_characters(text)
        ar_ratio = arabic_character_ratio(text)
        words = [w for w in text.split() if w.strip()]
        if not words:
            return 0.0

        # Valid Arabic words containing at least 2 Arabic letters
        valid_ar_words = sum(1 for w in words if count_arabic_characters(w) >= 2)
        # Penalize isolated single-character noise fragments
        noise_tokens = sum(1 for w in words if len(w) == 1 and not w.isdigit())
        noise_penalty = noise_tokens * 1.5

        return (ar_chars * 1.0) + (valid_ar_words * 4.0) + (ar_ratio * 25.0) - noise_penalty

    @staticmethod
    def _clean_ocr_lines_rtl(text: str) -> str:
        """
        Clean raw OCR output while strictly preserving proper Arabic RTL logical order
        and readable line breaks (removing garbage control characters and empty noise lines).
        """
        if not text:
            return ""

        cleaned = clean_arabic_text(text, strip_diacritics=False, auto_fix_bidi=True)
        # Strip invisible directional marks (RLM/LRM) injected by OCR engines
        cleaned = re.sub(r"[\u200e\u200f\u202a-\u202e\ufeff]", "", cleaned)
        # Repair common Tesseract vertical-stroke OCR misreads where thin Arabic Alef ('ا') is read as '|', '!', or '١'
        cleaned = re.sub(r"(?:^|(?<=\s))[|!١]+(?=ل[\u0621-\u064Aأإآ])", "ا", cleaned)
        cleaned = re.sub(r"[|!]+(?=ل[\u0621-\u064Aأإآ])", "ا", cleaned)
        cleaned = re.sub(r"[|!]+(?=لى\b)", "إ", cleaned)
        cleaned = re.sub(r"(?:^|(?<=\s))[|!]+(?=[\u0621-\u064Aأإآ]{2,})", "ا", cleaned)
        cleaned = re.sub(r"(?<=[\u0621-\u064A])[|]+(?=[\u0621-\u064A])", "ا", cleaned)

        lines = []
        for raw_line in cleaned.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            # Drop stray single-punctuation noise lines (e.g. "|" or "." or "-")
            if not line:
                continue
            if len(line) == 1 and not re.match(r"[\u0621-\u064A0-9A-Za-z]", line):
                continue
            lines.append(line)

        return "\n".join(lines).strip()

    @staticmethod
    def has_readable_text(text: str) -> bool:
        """
        Verify whether OCR output contains genuinely readable Arabic (or meaningful text)
        rather than empty/random symbol noise from a blank or non-text image.
        """
        if not text or not text.strip():
            return False
        ar_chars = count_arabic_characters(text)
        alnum_chars = len(re.findall(r"[\u0621-\u064AA-Za-z0-9]", text))
        return ar_chars >= 3 or alnum_chars >= 8

    # -------------------------------------------------------------------------
    # Main Extraction API
    # -------------------------------------------------------------------------

    def extract_text_from_image(
        self,
        img: Image.Image,
        lang: str = DEFAULT_OCR_LANG,
        enhance: bool = True,
        is_uploaded_image: bool = False
    ) -> str:
        """
        Perform high-accuracy Arabic OCR on a PIL image with automatic preprocessing.
        For uploaded images (PNG/JPG/WEBP/BMP/TIFF), runs multi-pass preprocessing
        (enhanced grayscale + adaptive threshold fallback) and selects the cleanest
        RTL Arabic text while preserving line breaks.
        """
        if not self.is_configured:
            logger.warning("OCR engine not configured: %s", self.status_message)
            return ""

        candidates: list[Tuple[float, str]] = []

        if enhance:
            # Pass 1: Denoised + CLAHE enhanced grayscale (best for digital images & crisp scans)
            enhanced_img = self.preprocess_image_for_arabic_ocr(img, mode="enhanced")
            txt_enh = self._dispatch_ocr(enhanced_img, lang, prefer_psm6=is_uploaded_image)
            clean_enh = self._clean_ocr_lines_rtl(txt_enh)
            score_enh = self._score_arabic_ocr_output(clean_enh)
            candidates.append((score_enh, clean_enh))

            # Pass 2: For uploaded photos/faint scans (or if Pass 1 had low Arabic yield),
            # also evaluate adaptive Gaussian thresholding and pick the best Arabic output
            if is_uploaded_image or len(clean_enh) < 35 or count_arabic_characters(clean_enh) < 15:
                adaptive_img = self.preprocess_image_for_arabic_ocr(img, mode="adaptive")
                txt_adap = self._dispatch_ocr(adaptive_img, lang, prefer_psm6=True)
                clean_adap = self._clean_ocr_lines_rtl(txt_adap)
                score_adap = self._score_arabic_ocr_output(clean_adap)
                candidates.append((score_adap, clean_adap))

            # Pass 3: If both are still sparse, try Otsu thresholding
            best_so_far = max(candidates, key=lambda x: x[0])[1] if candidates else ""
            if len(best_so_far) < 20:
                otsu_img = self.preprocess_image_for_arabic_ocr(img, mode="otsu")
                txt_otsu = self._dispatch_ocr(otsu_img, lang, prefer_psm6=True)
                clean_otsu = self._clean_ocr_lines_rtl(txt_otsu)
                score_otsu = self._score_arabic_ocr_output(clean_otsu)
                candidates.append((score_otsu, clean_otsu))
        else:
            raw = self._dispatch_ocr(img, lang, prefer_psm6=is_uploaded_image)
            clean_raw = self._clean_ocr_lines_rtl(raw)
            candidates.append((self._score_arabic_ocr_output(clean_raw), clean_raw))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1] if candidates else ""

    def _dispatch_ocr(self, img: Image.Image, lang: str, prefer_psm6: bool = False) -> str:
        """Dispatch preprocessed image to Tesseract (with smart PSM selection) or WinOCR."""
        if self.has_tesseract_arabic or self.active_engine == "tesseract":
            if prefer_psm6:
                # Compare PSM 6 (uniform text block, great for RTL lines) vs PSM 3 (auto layout)
                res6 = self._ocr_with_tesseract(img, lang, psm=6)
                res3 = self._ocr_with_tesseract(img, lang, psm=3)
                s6 = self._score_arabic_ocr_output(res6)
                s3 = self._score_arabic_ocr_output(res3)
                best = res6 if s6 >= s3 else res3
                if best and len(best.strip()) >= 3:
                    return best
                for alt_psm in (4, 11, 13):
                    alt_res = self._ocr_with_tesseract(img, lang, psm=alt_psm)
                    if alt_res and len(alt_res.strip()) >= 2:
                        return alt_res
                return best or ""
            else:
                res = self._ocr_with_tesseract(img, lang, psm=3)
                if res and len(res.strip()) >= 3:
                    return res
                for alt_psm in (6, 13, 8):
                    alt_res = self._ocr_with_tesseract(img, lang, psm=alt_psm)
                    if alt_res and len(alt_res.strip()) >= 2:
                        return alt_res
                return res or ""

        if self.has_winocr_arabic:
            try:
                res = self._ocr_with_winocr(img)
                if res:
                    return res
            except Exception as e:
                logger.warning(f"WinOCR fallback failed: {e}")

        return self._ocr_with_tesseract(img, lang, psm=6)

    def _ocr_with_winocr(self, img: Image.Image) -> str:
        """Execute Windows Native OCR synchronously."""
        if not HAS_WINOCR:
            return ""
        try:
            res = winocr.recognize_pil_sync(img, lang=WINOCR_LANG)
            if isinstance(res, dict):
                return res.get("text", "")
            return getattr(res, "text", "") or ""
        except Exception as e:
            logger.error(f"WinOCR execution failed: {e}")
            return ""

    def _ocr_with_tesseract(self, img: Image.Image, lang: str, psm: int = 6) -> str:
        """Execute Tesseract LSTM OCR ('ara') via pytesseract with clean Arabic spacing."""
        try:
            target_lang = lang if self.has_tesseract_arabic else FALLBACK_OCR_LANG
            prefix_opt = f"--tessdata-dir {self.tessdata_dir} " if self.tessdata_dir else ""
            custom_config = f"{prefix_opt}--oem 1 --psm {psm} --dpi 300"
            return pytesseract.image_to_string(img, lang=target_lang, config=custom_config)
        except Exception as e:
            logger.error(f"Tesseract execution failed: {e}")
            return ""

    def _run_async(self, coro):
        """Safely execute an async coroutine across sync / threaded / Streamlit environments."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(asyncio.run, coro)
                    return future.result()
            else:
                return loop.run_until_complete(coro)
        except RuntimeError:
            return asyncio.run(coro)
