import json
import tempfile
import unittest
from pathlib import Path

from tinai_gui import (
    DEFAULT_SETTINGS,
    GENRES,
    expected_book_ids,
    load_settings,
    model_matches_current_library,
    resource_root,
    save_settings,
    user_data_root,
)
from train import load_manifest


class DesktopAppTests(unittest.TestCase):
    def test_genres_match_training_manifest(self):
        manifest = load_manifest(resource_root())
        self.assertEqual(set(GENRES.values()), {"all", *manifest.keys()})
        self.assertEqual(len(GENRES), 20)

    def test_manifest_book_ids_are_expected_and_unique(self):
        ids = expected_book_ids()
        self.assertEqual(len(ids), 47)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(model_matches_current_library({"summary": {"book_ids": ids}}))
        self.assertFalse(model_matches_current_library({"summary": {"book_ids": []}}))

    def test_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            settings = dict(DEFAULT_SETTINGS)
            settings.update({
                "theme": "Light",
                "default_genre": "poetry",
                "reply_words": 48,
                "save_chat_history": True,
                "ask_before_training": False,
            })
            save_settings(settings, path)
            loaded = load_settings(path)
            self.assertEqual(loaded, settings)

    def test_invalid_settings_fall_back_to_safe_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(
                json.dumps({"theme": "ultraviolet", "default_genre": "not-a-genre", "reply_words": 999}),
                encoding="utf-8",
            )
            loaded = load_settings(path)
            self.assertEqual(loaded["theme"], DEFAULT_SETTINGS["theme"])
            self.assertEqual(loaded["default_genre"], DEFAULT_SETTINGS["default_genre"])
            self.assertEqual(loaded["reply_words"], DEFAULT_SETTINGS["reply_words"])

    def test_paths_are_path_objects(self):
        self.assertIsInstance(resource_root(), Path)
        self.assertIsInstance(user_data_root(), Path)


if __name__ == "__main__":
    unittest.main()
