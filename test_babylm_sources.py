import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.audit_babylm_sources import (
    OFFICIAL_CARD_TOTAL_TOKENS,
    OFFICIAL_CARD_TOKEN_COUNTS,
    audit_babylm_sources,
)


class BabyLMSourceAuditTests(unittest.TestCase):
    def write_sources(self, root: Path) -> None:
        for filename in OFFICIAL_CARD_TOKEN_COUNTS:
            (root / filename).write_text(
                "A simple sentence.\n\nAnother short sample line.\n",
                encoding="utf-8",
            )

    def test_audits_and_hashes_all_six_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_sources(root)
            report = audit_babylm_sources(root, revision="test-revision")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["dataset_revision_recorded_by_user"], "test-revision")
            self.assertEqual(set(report["files"]), set(OFFICIAL_CARD_TOKEN_COUNTS))
            self.assertEqual(
                report["totals"]["dataset_card_reported_tokens_for_present_files"],
                OFFICIAL_CARD_TOTAL_TOKENS,
            )
            self.assertEqual(report["totals"]["nonempty_lines"], 12)
            self.assertEqual(report["totals"]["blank_lines"], 6)
            for stats in report["files"].values():
                self.assertEqual(len(stats["sha256"]), 64)
                self.assertEqual(stats["invalid_utf8_lines"], 0)
                self.assertEqual(stats["nonempty_lines"], 2)

    def test_reports_missing_and_unexpected_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_sources(root)
            (root / "extra.txt").write_text("Unexpected source.\n", encoding="utf-8")
            (root / "switchboard.train.txt").unlink()
            report = audit_babylm_sources(root)
            self.assertEqual(report["status"], "warnings")
            self.assertEqual(report["missing_files"], ["switchboard.train.txt"])
            self.assertEqual(report["unexpected_txt_files"], ["extra.txt"])

    def test_invalid_utf8_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_sources(root)
            source = root / "bnc_spoken.train.txt"
            source.write_bytes(source.read_bytes() + b"\xff\xfe\n")
            report = audit_babylm_sources(root)
            self.assertEqual(report["status"], "warnings")
            self.assertEqual(report["files"]["bnc_spoken.train.txt"]["invalid_utf8_lines"], 1)


if __name__ == "__main__":
    unittest.main()
