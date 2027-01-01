import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from update_manager import current_version, is_newer_version, version_key, _download_verified


class UpdateManagerTests(unittest.TestCase):
    def test_versions_compare_numerically(self):
        self.assertTrue(is_newer_version("0.1.12", "0.1.9"))
        self.assertFalse(is_newer_version("0.1.9", "0.1.12"))
        self.assertFalse(is_newer_version("v0.1.9", "0.1.9"))
        self.assertEqual(version_key("v2.10.3"), (2, 10, 3))

    def test_invalid_version_is_rejected(self):
        with self.assertRaises(ValueError):
            version_key("latest")

    def test_missing_version_file_uses_initial_version(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(current_version(Path(folder)), "0.1.0")

    def test_download_requires_matching_sha256(self):
        payload = b"verified test update"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "TinAI.exe"
            with patch("update_manager._request", return_value=payload):
                self.assertEqual(_download_verified("https://github.com/example/file", destination, expected), destination)
            self.assertEqual(destination.read_bytes(), payload)
            with patch("update_manager._request", return_value=b"tampered"):
                with self.assertRaises(RuntimeError):
                    _download_verified("https://github.com/example/file", destination, expected)


if __name__ == "__main__":
    unittest.main()
