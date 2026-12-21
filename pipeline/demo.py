"""
ArabicDoc Intelligence - Pipeline CLI Demonstration Tool
========================================================
Validates PDF ingestion, selectable text extraction, scanned page detection,
Arabic OCR execution, and internal title discovery from the command line.

Usage:
    python -m pipeline.demo <path_to_pdf>
    python -m pipeline.demo sample_data/بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf
    python -m pipeline.demo sample_data/وثيقة_ممسوحة_التعرف_الضوئي_على_الحروف.pdf
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.pdf_processor import PDFProcessor
from backend.ocr_engine import ArabicOCREngine
from backend.title_extractor import ArabicTitleExtractor
from config.settings import MIN_PAGE_TEXT_CHARS


def run_pipeline_demo(pdf_path_str: str):
    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        print(f"Error: File not found at '{pdf_path}'")
        sys.exit(1)

    print("=" * 70)
    print("ArabicDoc Intelligence — PDF Extraction & Arabic OCR Validation")
    print("=" * 70)
    print(f"Input File:        {pdf_path.name}")
    print(f"File Path:         {pdf_path.resolve()}")
    print(f"File Size:         {pdf_path.stat().st_size / 1024:.1f} KB")
    print(f"OCR Trigger Limit: < {MIN_PAGE_TEXT_CHARS} usable characters per page")

    ocr_engine = ArabicOCREngine()
    ocr_status = ocr_engine.get_status()
    print(f"Active OCR Engine: {ocr_status.get('active_engine', 'none').upper()} - {ocr_status.get('message', '')}")
    print("-" * 70)

    pdf_proc = PDFProcessor(ocr_engine=ocr_engine)
    result = pdf_proc.process_pdf(pdf_path, filename=pdf_path.name)

    print(f"\nProcessing Summary:")
    print(f"• Total Pages:           {result['page_count']}")
    print(f"• Direct Text Pages:     {result['direct_page_count']}")
    print(f"• OCR Processed Pages:   {result['ocr_page_count']}")
    print(f"• Document Category:     {result['extraction_method'].upper()}")

    print("\nPage-by-Page Extraction Details:")
    for page in result["pages"]:
        p_num = page["page_number"]
        method = page["extraction_method"]
        is_scanned = page["is_scanned"]
        c_count = page["char_count"]
        w_count = page["word_count"]
        snippet = page["text"][:120].replace("\n", " ").strip()

        scanned_tag = "[SCANNED]" if is_scanned else "[DIGITAL TEXT]"
        print(f"  Page {p_num:02d} {scanned_tag:<14} | Method: {method.upper():<6} | {w_count:3d} words, {c_count:4d} chars")
        if snippet:
            print(f"          Snippet: \"{snippet}...\"")
        else:
            print("          Snippet: (No text extracted)")

    # Title Extraction
    title_ext = ArabicTitleExtractor()
    first_page_text = result["pages"][0]["text"] if result["pages"] else ""
    first_page_blocks = result.get("first_page_blocks", [])

    detected_title, conf, method_used = title_ext.extract_title(
        first_page_blocks=first_page_blocks,
        first_page_text=first_page_text,
        original_filename=pdf_path.name
    )

    print("-" * 70)
    print("Document Title Discovery:")
    print(f"• Detected Title:   \"{detected_title}\"")
    print(f"• Confidence Score: {conf:.0%}")
    print(f"• Discovery Method: {method_used}")
    print("=" * 70)
    print("Extraction & OCR Pipeline Validated Successfully!\n")


def main():
    parser = argparse.ArgumentParser(description="ArabicDoc Intelligence Pipeline Demo")
    parser.add_argument("pdf_path", nargs="?", help="Path to Arabic PDF document to test")
    args = parser.parse_args()

    if not args.pdf_path:
        print("Usage: python -m pipeline.demo <path_to_pdf>")
        print("\nAvailable sample files for testing:")
        sample_dir = ROOT_DIR / "sample_data"
        if sample_dir.exists():
            for f in sample_dir.glob("*.pdf"):
                print(f"  - python -m pipeline.demo sample_data/{f.name}")
        sys.exit(0)

    run_pipeline_demo(args.pdf_path)


if __name__ == "__main__":
    main()
