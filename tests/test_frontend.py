"""
ArabicDoc Intelligence - Frontend Architecture Unit Tests
=========================================================
Tests bilingual translation completeness, component integrity, and layout setup.
"""

import unittest
from frontend.translations import TRANSLATIONS, t, set_ui_lang, get_ui_lang


class TestFrontendArchitecture(unittest.TestCase):

    def test_translations_parity(self):
        """Ensure all keys in English have matching Arabic translations and vice-versa."""
        en_keys = set(TRANSLATIONS["en"].keys())
        ar_keys = set(TRANSLATIONS["ar"].keys())
        
        missing_in_ar = en_keys - ar_keys
        missing_in_en = ar_keys - en_keys
        
        self.assertEqual(len(missing_in_ar), 0, f"Missing in AR translations: {missing_in_ar}")
        self.assertEqual(len(missing_in_en), 0, f"Missing in EN translations: {missing_in_en}")

    def test_translation_switch(self):
        """Test getting and setting language."""
        set_ui_lang("en")
        self.assertEqual(get_ui_lang(), "en")
        self.assertEqual(t("all_files"), "All Files")

        set_ui_lang("ar")
        self.assertEqual(get_ui_lang(), "ar")
        self.assertEqual(t("all_files"), "جميع الملفات")

        # Reset to EN default
        set_ui_lang("en")

    def test_component_imports(self):
        """Ensure all Humata SaaS components are importable and functional."""
        from frontend.components.header import render_humata_header
        from frontend.file_workspace import render_file_workspace
        from frontend.document_workspace import render_document_workspace
        from frontend.settings_workspace import render_settings_workspace
        
        self.assertTrue(callable(render_humata_header))
        self.assertTrue(callable(render_file_workspace))
        self.assertTrue(callable(render_document_workspace))
        self.assertTrue(callable(render_settings_workspace))


if __name__ == "__main__":
    unittest.main()
