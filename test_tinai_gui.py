import unittest
from pathlib import Path

from tinai_gui import GENRES, resource_root, user_data_root


class DesktopAppTests(unittest.TestCase):
    def test_genres_match_training_manifest(self):
        self.assertEqual(
            set(GENRES.values()),
            {"all", "fiction", "drama", "civic_essays", "expository"},
        )

    def test_paths_are_path_objects(self):
        self.assertIsInstance(resource_root(), Path)
        self.assertIsInstance(user_data_root(), Path)


if __name__ == "__main__":
    unittest.main()
