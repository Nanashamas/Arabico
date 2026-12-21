"""
Unit Tests for Arabic NLP and Text Utilities
"""

import unittest
from utils.arabic_utils import (
    remove_diacritics,
    remove_tatweel,
    normalize_arabic_letters,
    clean_arabic_text,
    count_arabic_characters,
    arabic_character_ratio,
    is_scanned_page,
    highlight_arabic_matches
)


class TestArabicUtils(unittest.TestCase):

    def test_remove_diacritics(self):
        text_with_tashkeel = "مُعَالَجَةُ اللُّغَاتِ الطَّبِيعِيَّةِ"
        expected = "معالجة اللغات الطبيعية"
        self.assertEqual(remove_diacritics(text_with_tashkeel), expected)

    def test_remove_tatweel(self):
        text_with_tatweel = "الـــذكـــاء الاصـــطـــنـــاعـــي"
        expected = "الذكاء الاصطناعي"
        self.assertEqual(remove_tatweel(text_with_tatweel), expected)

    def test_normalize_arabic_letters(self):
        text = "إبراهيم أحمد ومصطفى في القاهرة"
        normalized = normalize_arabic_letters(text, normalize_alef=True, normalize_ya=True, normalize_ta_marbuta=True)
        # إ -> ا, أ -> ا, ى -> ي, ة -> ه
        self.assertIn("ابراهيم", normalized)
        self.assertIn("احمد", normalized)
        self.assertIn("مصطفي", normalized)
        self.assertIn("القاهره", normalized)

    def test_count_arabic_characters(self):
        text = "مرحبا بالعالم 2026! Hello"
        count = count_arabic_characters(text)
        self.assertEqual(count, 12)  # "مرحبا بالعالم" has 12 Arabic letters

    def test_is_scanned_page_detection(self):
        # Empty or very short text -> Scanned
        is_scanned, reason = is_scanned_page("   ", min_chars=40)
        self.assertTrue(is_scanned)

        # Sufficient Arabic text -> Not scanned
        normal_arabic_page = "يعتبر التعلم العميق أحد أهم فروع الذكاء الاصطناعي الحديثة التي تعتمد على الشبكات العصبية الاصطناعية متعددة الطبقات."
        is_scanned_normal, _ = is_scanned_page(normal_arabic_page, min_chars=40)
        self.assertFalse(is_scanned_normal)

    def test_highlight_arabic_matches(self):
        passage = "يعتبر البحث الدلالي نقلة نوعية في استرجاع المعلومات"
        query = "البحث الدلالي"
        highlighted = highlight_arabic_matches(passage, query)
        self.assertIn("<mark", highlighted)
        self.assertIn("البحث", highlighted)
        self.assertIn("الدلالي", highlighted)


if __name__ == "__main__":
    unittest.main()
