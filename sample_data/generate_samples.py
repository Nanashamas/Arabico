"""
ArabicDoc Intelligence - Sample Arabic PDF Document Generator
==============================================================
Generates real Arabic test PDFs to demonstrate all required capabilities:
1. Normal text-based Arabic PDF (Artificial Intelligence & Machine Learning)
2. Normal text-based Arabic PDF (Information Retrieval & Semantic Search)
3. Scanned image-based Arabic PDF (Forces Arabic OCR detection and execution)
4. Mixed Arabic PDF (Direct text page + Scanned image page)
"""

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
try:
    import pymupdf as fitz
except ImportError:
    import fitz

SAMPLE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# Common Windows Arabic Font Paths
ARABIC_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\seguiemj.ttf"
]


def get_arabic_font_path() -> str:
    """Find a system TrueType font supporting Arabic."""
    for path in ARABIC_FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return ""


def create_text_pdf(output_path: Path, title: str, paragraphs: list, font_path: str):
    """Create a text-based Arabic PDF with font size hierarchy."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 size

    # Insert font if available
    font_name = "ar_font"
    if font_path and os.path.exists(font_path):
        page.insert_font(fontname=font_name, fontfile=font_path)
    else:
        font_name = "helv"

    # Title (Large font size 22pt)
    rect_title = fitz.Rect(50, 60, 545, 120)
    page.insert_textbox(rect_title, title, fontsize=20, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)

    # Subtitle / Header
    rect_sub = fitz.Rect(50, 125, 545, 155)
    page.insert_textbox(rect_sub, "المؤتمر العلمي الأول للذكاء الاصطناعي ومعالجة اللغات الطبيعية", fontsize=11, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)

    # Body paragraphs
    y = 175
    for p in paragraphs:
        rect_p = fitz.Rect(50, y, 545, y + 100)
        page.insert_textbox(rect_p, p, fontsize=12, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)
        y += 120

    doc.save(str(output_path))
    doc.close()
    print(f"Created text PDF: {output_path}")


def _render_arabic_page_as_bitmap(title: str, lines: list, font_path: str, dpi: int = 250) -> bytes:
    """
    Render properly shaped RTL Arabic text via PyMuPDF onto a raster PNG bitmap.
    Used to build authentic scanned/image-only PDF pages with ZERO underlying text layer
    and properly connected, unclipped Arabic script.
    """
    tmp_doc = fitz.open()
    page = tmp_doc.new_page(width=595, height=842)
    font_name = "ar_font"
    if font_path and os.path.exists(font_path):
        page.insert_font(fontname=font_name, fontfile=font_path)
    else:
        font_name = "helv"

    page.insert_textbox(
        fitz.Rect(50, 60, 545, 130),
        title,
        fontsize=20,
        fontname=font_name,
        align=fitz.TEXT_ALIGN_RIGHT
    )
    page.draw_line(fitz.Point(50, 138), fitz.Point(545, 138), color=(0.7, 0.7, 0.7), width=1)

    y = 160
    for line in lines:
        page.insert_textbox(
            fitz.Rect(50, y, 545, y + 75),
            line,
            fontsize=14,
            fontname=font_name,
            align=fitz.TEXT_ALIGN_RIGHT
        )
        y += 80

    pix = page.get_pixmap(dpi=dpi)
    png_bytes = pix.tobytes("png")
    tmp_doc.close()
    return png_bytes


def create_scanned_pdf(output_path: Path, title: str, text_lines: list, font_path: str):
    """
    Create a scanned/image-based Arabic PDF:
    Renders properly shaped Arabic text onto a raster bitmap, then embeds ONLY the image
    into the PDF WITHOUT any underlying text layer. PyMuPDF text extraction returns 0 characters,
    verifying automatic scanned page detection and triggering Arabic OCR!
    """
    png_bytes = _render_arabic_page_as_bitmap(title, text_lines, font_path, dpi=250)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=png_bytes)
    doc.save(str(output_path))
    doc.close()
    print(f"Created scanned PDF: {output_path}")


def create_mixed_pdf(output_path: Path, title: str, text_p: str, scanned_lines: list, font_path: str):
    """
    Create a mixed Arabic PDF:
    Page 1: Direct selectable Arabic text.
    Page 2: Scanned image with no text layer.
    """
    doc = fitz.open()

    # Page 1: Direct text
    page1 = doc.new_page(width=595, height=842)
    font_name = "ar_font"
    if font_path and os.path.exists(font_path):
        page1.insert_font(fontname=font_name, fontfile=font_path)
    else:
        font_name = "helv"

    page1.insert_textbox(fitz.Rect(50, 60, 545, 120), title, fontsize=20, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)
    page1.insert_textbox(fitz.Rect(50, 140, 545, 300), text_p, fontsize=12, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)

    # Page 2: Scanned image (ZERO text layer)
    page2 = doc.new_page(width=595, height=842)
    png_bytes = _render_arabic_page_as_bitmap(
        "الملحق الثاني: وثيقة ممسوحة ضوئيا",
        scanned_lines,
        font_path,
        dpi=250
    )
    page2.insert_image(fitz.Rect(0, 0, 595, 842), stream=png_bytes)

    doc.save(str(output_path))
    doc.close()
    print(f"Created mixed PDF: {output_path}")


def generate_all_samples():
    font_path = get_arabic_font_path()
    print(f"Using Arabic font: {font_path}")

    # 1. Text PDF: AI & Deep Learning
    create_text_pdf(
        output_path=SAMPLE_DIR / "بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf",
        title="مقدمة في الذكاء الاصطناعي والتعلم العميق",
        paragraphs=[
            "يعتبر الذكاء الاصطناعي أحد أهم العلوم التقنية المعاصرة التي تسعى إلى محاكاة القدرات الذهنية البشرية وأنماط عملها، مثل القدرة على التعلم والاستنتاج ورد الفعل السليم.",
            "يعتمد التعلم العميق على الشبكات العصبية الاصطناعية العميقة التي تتكون من طبقات متعددة قادرة على استخراج الخصائص والأنماط المعقدة من البيانات الضخمة والنصوص والصور.",
            "تطبيقات الذكاء الاصطناعي تشمل معالجة اللغات الطبيعية، والتعرف على الصوت، والرؤية الحاسوبية، والسيارات ذاتية القيادة، والرعاية الصحية المتقدمة والتشخيص الطبي."
        ],
        font_path=font_path
    )

    # 2. Text PDF: Information Retrieval & Semantic Search
    create_text_pdf(
        output_path=SAMPLE_DIR / "ورقة_علمية_البحث_الدلالي_واسترجاع_المعلومات.pdf",
        title="تقنيات استرجاع المعلومات والبحث الدلالي الحديث",
        paragraphs=[
            "يهدف استرجاع المعلومات إلى العثور على الوثائق والمستندات غير المهيكلة التي تلبي حاجة المستخدم المعرفية من بين مجموعات بيانات ضخمة ومخزنة رقمياً.",
            "يمثل البحث الدلالي نقلة نوعية مقارنة بالبحث المعجمي التقليدي، حيث يعتمد على المتجهات الرقمية الكثيفة ونماذج المحولات اللغوية لفهم المعاني والسياق المفاهيمي وليس مجرد تطابق الكلمات.",
            "يستخدم قياس تشابه جيب التمام لمقارنة متجه الاستعلام مع متجهات فقرات المستندات لتحديد درجة التقارب الدلالي وترتيب النتائج حسب الأهمية."
        ],
        font_path=font_path
    )

    # 3. Scanned PDF: Document Image
    create_scanned_pdf(
        output_path=SAMPLE_DIR / "وثيقة_ممسوحة_التعرف_الضوئي_على_الحروف.pdf",
        title="التعرف الضوئي على الحروف للنصوص العربية",
        text_lines=[
            "تعد تقنية التعرف الضوئي على المحارف العربية خطوة أساسية لرقمنة الأرشيف الورقي.",
            "تواجه اللغة العربية تحديات فريدة في التعرف الضوئي نظراً لاتصال الحروف ووجود النقاط والتشكيل.",
            "يتم استخدام محرك تيسيراكت مفتوح المصدر مع النماذج المدربة للغة العربية لاستخراج النصوص من الصور.",
            "تسهم هذه المنظومة في تحويل الصور والمستندات الممسوحة إلى نصوص قابلة للبحث والفهرسة الدلالية."
        ],
        font_path=font_path
    )

    # 4. Mixed PDF: Hybrid Direct + Scanned
    create_mixed_pdf(
        output_path=SAMPLE_DIR / "تقرير_مختلط_معالجة_اللغات_الطبيعية.pdf",
        title="تطور معالجة اللغات الطبيعية في العالم العربي",
        text_p="شهدت معالجة اللغات الطبيعية للغة العربية قفزات نوعية في السنوات الأخيرة بفضل ظهور نماذج التضمين الدلالي ونماذج المحولات الكبيرة.",
        scanned_lines=[
            "توضح هذه الصفحة الممسوحة نموذج التقييم الإحصائي للمصنفات الآلية.",
            "تمت أرشفة هذه الملاحظات يدوياً وتتطلب معالجة ضوئية لاستخراج الكلمات الدلالية."
        ],
        font_path=font_path
    )


if __name__ == "__main__":
    generate_all_samples()
