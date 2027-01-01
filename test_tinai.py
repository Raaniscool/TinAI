import unittest

from train import START, SEPARATOR, add_book_counts, strip_gutenberg_boilerplate, tokenize
from tinai import generate_reply


class CorpusTests(unittest.TestCase):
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
