import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.prepare_fineweb_edu import prepare_records


def record(text, score=4, language="en"):
    return {"text": text, "score": score, "language": language}


class FineWebPreparationTests(unittest.TestCase):
    def test_filters_quality_language_and_exact_duplicates(self):
        # Distinct fingerprints distribute across splits; use many records so
        # every split is represented deterministically.
        rows = [
            record(f"English educational document number {i}. " + ("Useful context. " * 30))
            for i in range(120)
        ]
        rows.extend([
            record(rows[0]["text"]),
            record("Low score " + ("x" * 300), score=1),
            record("French " + ("x" * 300), language="fr"),
            {"text": "No quality score " + ("x" * 300)},
        ])
        with tempfile.TemporaryDirectory() as temporary:
            report = prepare_records(rows, temporary, target_words=1_000_000)
            self.assertEqual(report["counts"]["exact_duplicates_removed"], 1)
            self.assertEqual(report["counts"]["below_quality_threshold"], 1)
            self.assertEqual(report["counts"]["non_english_records"], 1)
            self.assertEqual(report["counts"]["missing_or_invalid_scores"], 1)
            self.assertEqual(report["counts"]["accepted_documents"], 120)
            for name in ("train", "validation", "test"):
                self.assertGreater(report["splits"][name]["documents"], 0)
                self.assertTrue((Path(temporary) / f"{name}.jsonl").is_file())

    def test_target_word_limit_stops_streaming(self):
        rows = [
            record(f"Document {i}. " + ("word " * 30))
            for i in range(100)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            report = prepare_records(rows, temporary, target_words=1200)
            self.assertEqual(report["counts"]["target_reached"], 1)
            self.assertGreaterEqual(report["accepted_words_approximate"], 1200)
            self.assertLess(report["counts"]["records_seen"], 100)

    def test_empty_or_invalid_quality_stream_fails_clearly(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "all three non-empty splits"):
                prepare_records(
                    [record("Too short", score=1)],
                    temporary,
                    target_words=100,
                )


if __name__ == "__main__":
    unittest.main()
