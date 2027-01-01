import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

from tinai_gui import (
    DEFAULT_SETTINGS,
    GENRES,
    TinAIApp,
    load_custom_txt_sources,
    load_saved_model,
    save_custom_txt_sources,
    expected_book_ids,
    load_settings,
    model_matches_current_library,
    resource_root,
    save_settings,
    user_data_root,
)
from train import load_manifest, manifest_fingerprint


class DesktopAppTests(unittest.TestCase):
    def test_genres_match_training_manifest(self):
        manifest = load_manifest(resource_root())
        self.assertEqual(set(GENRES.values()), {"all", "custom_texts", *manifest.keys()})
        self.assertEqual(len(GENRES), 23)

    def test_manifest_book_ids_are_expected_and_unique(self):
        ids = expected_book_ids()
        self.assertEqual(len(ids), 78)
        self.assertEqual(len(ids), len(set(ids)))
        current_model = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "corpora": {
                "fiction": {
                    "sentence_index": [],
                    "sentence_document_frequency": {},
                }
            },
            "summary": {
                "book_ids": ids,
                "library_fingerprint": manifest_fingerprint(load_manifest(resource_root())),
            },
        }
        self.assertTrue(model_matches_current_library(current_model))
        self.assertFalse(model_matches_current_library({"summary": {"book_ids": ids}}))
        self.assertFalse(model_matches_current_library({
            **current_model, "format_version": 1
        }))
        self.assertFalse(model_matches_current_library({"summary": {"book_ids": []}}))

    def test_bundled_pretrained_model_is_installed_when_local_model_is_missing_or_stale(self):
        manifest = load_manifest(resource_root())
        model = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "corpora": {"fiction": {
                "associations": {},
                "transitions": {},
                "sentence_index": [],
                "sentence_document_frequency": {},
            }},
            "summary": {
                "book_ids": expected_book_ids(),
                "library_fingerprint": manifest_fingerprint(manifest),
                "pretrained": True,
            },
        }
        with tempfile.TemporaryDirectory() as folder:
            bundle_root = Path(folder) / "bundle"
            packaged_model = bundle_root / "models" / "tinai_model.json"
            packaged_model.parent.mkdir(parents=True)
            (bundle_root / "corpora.json").write_text(json.dumps(manifest), encoding="utf-8")
            packaged_model.write_text(json.dumps(model), encoding="utf-8")

            for initial in (
                None,
                {
                    "format_version": 2,
                    "model_type": "word_trigram_markov_with_learned_associations",
                    "corpora": {"old": {}},
                    "summary": {"book_ids": [1]},
                },
            ):
                local_path = Path(folder) / ("missing" if initial is None else "stale") / "tinai_model.json"
                if initial is not None:
                    local_path.parent.mkdir(parents=True)
                    local_path.write_text(json.dumps(initial), encoding="utf-8")
                with patch("tinai_gui.RESOURCE_ROOT", bundle_root), patch("tinai_gui.MODEL_PATH", local_path):
                    loaded = load_saved_model()
                self.assertEqual(loaded, model)
                self.assertEqual(json.loads(local_path.read_text(encoding="utf-8")), model)

    def test_custom_txt_corpus_survives_a_builtin_library_update(self):
        manifest = load_manifest(resource_root())
        bundled = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "corpora": {"fiction": {
                "associations": {},
                "transitions_4gram": {},
                "sentence_index": [],
                "sentence_document_frequency": {},
            }},
            "summary": {
                "books": 78,
                "training_words": 1000,
                "genres": 1,
                "book_ids": expected_book_ids(),
                "library_fingerprint": manifest_fingerprint(manifest),
                "pretrained": True,
            },
        }
        custom = {
            "description": "User TXT corpus",
            "book_count": 1,
            "training_words": 25,
            "source_files": ["my-notes.txt"],
            "associations": {"hello": [["hello\u241fthere\u241ffriend", 1]]},
            "transitions_4gram": {"hello\u241fthere\u241ffriend": [[".", 1]]},
            "sentence_index": ["Hello there, friend!"],
            "sentence_document_frequency": {"hello": 1, "there": 1, "friend": 1},
        }
        stale_local = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "corpora": {"custom_texts": custom},
            "summary": {"book_ids": [1], "library_fingerprint": "old-library"},
        }
        with tempfile.TemporaryDirectory() as folder:
            bundle_root = Path(folder) / "bundle"
            (bundle_root / "models").mkdir(parents=True)
            (bundle_root / "corpora.json").write_text(json.dumps(manifest), encoding="utf-8")
            (bundle_root / "models" / "tinai_model.json").write_text(json.dumps(bundled), encoding="utf-8")
            local_path = Path(folder) / "local" / "tinai_model.json"
            local_path.parent.mkdir(parents=True)
            local_path.write_text(json.dumps(stale_local), encoding="utf-8")
            with patch("tinai_gui.RESOURCE_ROOT", bundle_root), patch("tinai_gui.MODEL_PATH", local_path):
                loaded = load_saved_model()
            self.assertEqual(loaded["corpora"]["custom_texts"], custom)
            self.assertEqual(loaded["summary"]["custom_text_files"], ["my-notes.txt"])
            self.assertEqual(loaded["summary"]["custom_text_training_words"], 25)
            self.assertEqual(loaded["summary"]["training_words"], 1025)
            saved = json.loads(local_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["corpora"]["custom_texts"], custom)

    def test_no_reply_is_explained_in_chat_instead_of_being_silent(self):
        app = object.__new__(TinAIApp)
        app.prompt_var = MagicMock()
        app.prompt_var.get.return_value = "a prompt with no match"
        app.training = False
        app.model = {"corpora": {"fiction": {}}}
        app.chat_genre_var = MagicMock()
        app.chat_genre_var.get.return_value = "All styles"
        app.chat_reply_words_var = MagicMock()
        app.chat_reply_words_var.get.return_value = "24"
        app.status_var = MagicMock()
        app._append = MagicMock()
        with patch("tinai_gui.generate_reply", return_value=None):
            app.send_message()
        system_messages = [
            call.args[1] for call in app._append.call_args_list
            if call.args and call.args[0] == "System"
        ]
        self.assertEqual(len(system_messages), 1)
        self.assertIn("couldn't find a complete learned sentence", system_messages[0])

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

    def test_custom_txt_source_list_round_trip_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom_txt_sources.json"
            selected = [str(Path(folder) / "one.txt"), str(Path(folder) / "two.TXT")]
            save_custom_txt_sources(selected, path)
            self.assertEqual(load_custom_txt_sources(path), selected)
            path.write_text(json.dumps(selected + [str(Path(folder) / "notes.md"), 42]), encoding="utf-8")
            self.assertEqual(load_custom_txt_sources(path), selected)
    def test_paths_are_path_objects(self):
        self.assertIsInstance(resource_root(), Path)
        self.assertIsInstance(user_data_root(), Path)


if __name__ == "__main__":
    unittest.main()
