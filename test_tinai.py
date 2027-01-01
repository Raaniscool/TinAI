import ssl
import unittest
import urllib.error
from pathlib import Path

from train import (
    BOOK_LIMIT,
    START,
    SEPARATOR,
    _SSL_CONTEXT,
    add_book_counts,
    is_certificate_verification_error,
    load_manifest,
    strip_gutenberg_boilerplate,
    tokenize,
)
from tinai import generate_reply


class CorpusTests(unittest.TestCase):
    def test_https_context_requires_valid_certificates_and_hostnames(self):
        self.assertEqual(_SSL_CONTEXT.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(_SSL_CONTEXT.check_hostname)

    def test_certificate_error_is_detected_inside_url_error(self):
        wrapped = urllib.error.URLError(
            ssl.SSLCertVerificationError(
                "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"
            )
        )
        self.assertTrue(is_certificate_verification_error(wrapped))

    def test_unrelated_download_error_is_not_misclassified_as_certificate_error(self):
        self.assertFalse(is_certificate_verification_error(TimeoutError("timed out")))
    def test_manifest_has_many_distinct_corpora_and_unique_sources(self):
        manifest = load_manifest(Path(__file__).resolve().parent)
        self.assertEqual(len(manifest), 19)
        source_ids = [
            book["id"]
            for corpus in manifest.values()
            for book in corpus["books"]
        ]
        self.assertEqual(len(source_ids), 47)
        self.assertEqual(len(source_ids), len(set(source_ids)))
        for corpus in manifest.values():
            self.assertTrue(corpus["description"])
            self.assertTrue(corpus["books"])
            for book in corpus["books"]:
                self.assertTrue(book["title"])
                self.assertTrue(book["author"])
                self.assertTrue(book["url"].startswith("https://www.gutenberg.org/ebooks/"))

    def test_training_cap_keeps_large_model_manageable(self):
        self.assertEqual(BOOK_LIMIT, 8_000)

    def test_strips_gutenberg_license_wrapper(self):
        source = (
            "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
            "A human wrote this sentence.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        )
        self.assertEqual(
            strip_gutenberg_boilerplate(source).strip(),
            "A human wrote this sentence.",
        )

    def test_tokenizer_keeps_sentence_punctuation(self):
        self.assertEqual(
            tokenize("Hello, there!"),
            ["hello", ",", "there", "!"],
        )

    def test_training_builds_start_context(self):
        transitions = {}
        words, sentences = add_book_counts(
            transitions,
            "One small sentence. Another short sentence!",
            100,
        )
        self.assertGreater(words, 0)
        self.assertGreaterEqual(sentences, 2)
        start_key = START + SEPARATOR + START
        self.assertIn(start_key, transitions)

    def test_word_limit_does_not_count_punctuation(self):
        transitions = {}
        words, _ = add_book_counts(transitions, "One, small sentence.", 3)
        self.assertEqual(words, 3)


class GenerationTests(unittest.TestCase):
    def test_toy_model_generates_a_sentence(self):
        start = START + SEPARATOR + START
        start_hello = START + SEPARATOR + "hello"
        hello_world = "hello" + SEPARATOR + "world"
        toy_model = {
            "corpora": {
                "fiction": {
                    "transitions": {
                        start: [["hello", 1]],
                        start_hello: [["world", 1]],
                        hello_world: [[".", 1]],
                    }
                }
            }
        }
        self.assertEqual(generate_reply(toy_model, genre="fiction"), "Hello world.")


if __name__ == "__main__":
    unittest.main()
