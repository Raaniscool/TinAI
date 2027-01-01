import json
from collections import Counter
import ssl
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from train import (
    BOOK_LIMIT,
    START,
    SEPARATOR,
    _SSL_CONTEXT,
    add_book_counts,
    build_custom_text_corpus,
    clean_training_text,
    read_local_txt,
    is_certificate_verification_error,
    load_manifest,
    manifest_fingerprint,
    strip_gutenberg_boilerplate,
    tokenize,
    train_model,
)
from tinai import generate_markov_reply, generate_reply, rank_association_starts, rank_sentence_candidates


class CorpusTests(unittest.TestCase):
    def test_manifest_fingerprint_is_stable_and_sensitive_to_manifest_changes(self):
        manifest = {"fiction": {"description": "Stories", "books": [{"id": 1}]}}
        reordered = {"fiction": {"books": [{"id": 1}], "description": "Stories"}}
        changed = {"fiction": {"description": "Stories", "books": [{"id": 2}]}}
        self.assertEqual(manifest_fingerprint(manifest), manifest_fingerprint(reordered))
        self.assertNotEqual(manifest_fingerprint(manifest), manifest_fingerprint(changed))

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
    def test_custom_text_corpus_learns_multiple_txt_files_and_caps_each_file(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.txt"
            second = Path(folder) / "second.txt"
            first.write_text("One two three four five.", encoding="utf-8")
            second.write_text("Six seven eight nine ten.", encoding="utf-8")
            corpus = build_custom_text_corpus([first, second], word_limit=3)
            self.assertEqual(corpus["book_count"], 2)
            self.assertEqual(corpus["training_words"], 6)
            self.assertEqual(corpus["source_files"], ["first.txt", "second.txt"])
            self.assertGreater(corpus["context_count"], 0)

    def test_custom_text_corpus_deduplicates_paths_and_reads_utf16(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unicode.txt"
            path.write_text("Cafe and naive text.", encoding="utf-16")
            corpus = build_custom_text_corpus([path, path])
            self.assertEqual(corpus["book_count"], 1)
            self.assertEqual(corpus["training_words"], 4)
            self.assertIn("Cafe", read_local_txt(path))

    def test_custom_text_corpus_rejects_non_txt_and_empty_text(self):
        with tempfile.TemporaryDirectory() as folder:
            wrong_type = Path(folder) / "notes.md"
            wrong_type.write_text("Some words here.", encoding="utf-8")
            empty = Path(folder) / "empty.txt"
            empty.write_text("123 !!!", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_custom_text_corpus([wrong_type])
            with self.assertRaises(RuntimeError):
                build_custom_text_corpus([empty])
    def test_train_model_includes_user_txt_as_a_separate_corpus(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "project"
            root.mkdir()
            data_root = Path(folder) / "tinai_data"
            manifest = {
                "fiction": {
                    "description": "Fixture corpus",
                    "books": [{"id": 7, "title": "Fixture book", "author": "Tester"}],
                }
            }
            (root / "corpora.json").write_text(json.dumps(manifest), encoding="utf-8")
            custom = Path(folder) / "my_notes.txt"
            custom.write_text("Local words teach TinAI patterns.", encoding="utf-8")

            def fake_download(book, raw_dir):
                raw_dir.mkdir(parents=True, exist_ok=True)
                source = raw_dir / f"{book['id']}.txt"
                source.write_text("A built in sample sentence.", encoding="utf-8")
                return source

            with patch("train.download_book", side_effect=fake_download):
                model_path = train_model(root, data_root=data_root, extra_text_paths=[custom])

            model = json.loads(model_path.read_text(encoding="utf-8"))
            self.assertEqual(model["format_version"], 4)
            self.assertEqual(
                model["model_type"],
                "sentence_retrieval_with_fourgram_markov_baseline",
            )
            self.assertIn("fiction", model["corpora"])
            self.assertIn("custom_texts", model["corpora"])
            self.assertGreater(
                model["corpora"]["custom_texts"]["association_count"], 0
            )
            self.assertGreater(
                model["corpora"]["custom_texts"]["sentence_count"], 0
            )
            self.assertEqual(
                model["corpora"]["custom_texts"]["sentence_index"],
                ["Local words teach TinAI patterns."],
            )
            self.assertIn(
                "local",
                model["corpora"]["custom_texts"]["sentence_document_frequency"],
            )
            self.assertEqual(model["summary"]["books"], 2)
            self.assertEqual(model["summary"]["gutenberg_books"], 1)
            self.assertEqual(model["summary"]["custom_text_files"], ["my_notes.txt"])
            self.assertEqual(model["summary"]["source"], "Project Gutenberg original plain-text ebooks + user-selected local TXT files")
            self.assertEqual(custom.read_text(encoding="utf-8"), "Local words teach TinAI patterns.")
    def test_manifest_has_many_distinct_corpora_and_unique_sources(self):
        manifest = load_manifest(Path(__file__).resolve().parent)
        self.assertEqual(len(manifest), 21)
        source_ids = [
            book["id"]
            for corpus in manifest.values()
            for book in corpus["books"]
        ]
        self.assertEqual(len(source_ids), 78)
        self.assertEqual(len(source_ids), len(set(source_ids)))
        source_categories = {
            int(book["id"]): category
            for category, details in manifest.items()
            for book in details["books"]
        }
        self.assertEqual(source_categories[56289], "astronomy_and_space_science")
        self.assertEqual(source_categories[77859], "astronomy_and_space_science")
        self.assertEqual(source_categories[5726], "nature_and_field_observation")
        self.assertEqual(source_categories[12228], "nature_and_field_observation")
        self.assertEqual(source_categories[22911], "expository")
        self.assertEqual(source_categories[37609], "expository")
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

    def test_cleaner_removes_title_page_metadata_and_table_of_contents(self):
        source = (
            "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
            "The Sample Adventure\n"
            "by Example Author\n"
            "Release Date: January 1, 1900\n"
            "Contents\n"
            "\n"
            "CHAPTER I. The Beginning 1\n"
            "CHAPTER II. The Journey 8\n"
            "\n"
            "The children opened the old wooden gate and discovered a garden "
            "that had been hidden behind the wall for many years.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***"
        )
        cleaned = clean_training_text(
            source, title="The Sample Adventure", author="Example Author"
        )
        self.assertNotIn("Example Author", cleaned)
        self.assertNotIn("Release Date", cleaned)
        self.assertNotIn("Contents", cleaned)
        self.assertNotIn("CHAPTER I", cleaned)
        self.assertIn("The children opened the old wooden gate", cleaned)

    def test_association_index_links_sentence_words_to_its_opening(self):
        transitions = {}
        associations = {}
        words, sentences = add_book_counts(
            transitions,
            "Butter contains fat and water. Cream is used to make butter.",
            100,
            associations,
        )
        self.assertEqual(sentences, 2)
        self.assertGreater(words, 0)
        starts = {prefix for prefix, _ in associations["butter"].most_common()}
        self.assertIn("butter" + SEPARATOR + "contains", starts)
        self.assertIn("cream" + SEPARATOR + "is", starts)


    def test_training_retains_only_complete_sentences_and_document_frequencies(self):
        sentence_index = []
        sentence_df = Counter()
        words, sentences = add_book_counts(
            {},
            "One complete sentence. Another sentence that is cut off.",
            4,
            transitions_4gram={},
            sentence_index=sentence_index,
            sentence_document_frequency=sentence_df,
        )
        self.assertEqual(words, 4)
        self.assertEqual(sentences, 2)
        self.assertEqual(sentence_index, ["One complete sentence."])
        self.assertEqual(sentence_df["one"], 1)
        self.assertEqual(sentence_df["sentence"], 1)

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
                    "sentence_count": 10,
                    "associations": {
                        "hello": [["hello" + SEPARATOR + "world", 1]],
                    },
                    "transitions": {
                        start: [["hello", 1]],
                        start_hello: [["world", 1]],
                        hello_world: [[".", 1]],
                    }
                }
            }
        }
        self.assertEqual(generate_markov_reply(toy_model, prompt="hello", genre="fiction"), "Hello world.")

    def test_prompt_uses_matching_terms_beyond_its_last_two_words(self):
        opening = "butter" + SEPARATOR + "contains"
        corpus = {
            "sentence_count": 100,
            "associations": {
                "butter": [[opening, 2]],
                "fat": [[opening, 1]],
            },
        }
        ranked = rank_association_starts(corpus, ["please", "butter", "fat"])
        self.assertEqual(ranked[0][1], opening)

    def test_retrieval_ignores_question_and_function_words_when_content_exists(self):
        corpus = {
            "sentence_count": 100,
            "associations": {
                "why": [["why" + SEPARATOR + "milk", 1]],
                "what": [["what" + SEPARATOR + "is", 1]],
                "plants": [["plants" + SEPARATOR + "need", 1]],
            },
        }
        ranked = rank_association_starts(corpus, ["why", "plants"])
        self.assertEqual(ranked[0][1], "plants" + SEPARATOR + "need")
        self.assertNotIn("why" + SEPARATOR + "milk", [prefix for _, prefix in ranked])

    def test_stopword_only_prompt_uses_its_most_informative_learned_word(self):
        corpus = {
            "sentence_count": 100,
            "associations": {
                "how": [["how" + SEPARATOR + "are" + SEPARATOR + "you", 1]],
                "are": [["are" + SEPARATOR + "you" + SEPARATOR + "well", 40]],
                "you": [["you" + SEPARATOR + "are" + SEPARATOR + "well", 60]],
            },
        }
        ranked = rank_association_starts(corpus, ["how", "are", "you"])
        self.assertTrue(ranked)
        self.assertEqual(
            ranked[0][1],
            "how" + SEPARATOR + "are" + SEPARATOR + "you",
        )

    def test_all_styles_prioritizes_dialogue_for_short_social_prompts(self):
        model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 100,
                    "associations": {"hello": [["hello" + SEPARATOR + "old" + SEPARATOR + "chap", 1]]},
                    "transitions": {"old" + SEPARATOR + "chap": [[".", 1]]},
                },
                "humorous_conversation": {
                    "sentence_count": 100,
                    "associations": {"hello": [["hello" + SEPARATOR + "there" + SEPARATOR + "friend", 1]]},
                    "transitions": {"there" + SEPARATOR + "friend": [["!", 1]]},
                },
            }
        }
        self.assertEqual(
            generate_markov_reply(model, "Hello", genre="all"),
            "Hello there friend!",
        )

    def test_all_styles_tries_another_genre_when_the_top_match_is_incomplete(self):
        model = {
            "corpora": {
                "strong_but_broken": {
                    "sentence_count": 100,
                    "associations": {
                        "plants": [["plants" + SEPARATOR + "need" + SEPARATOR + "sunlight", 3]],
                    },
                    "transitions": {},
                },
                "weaker_but_complete": {
                    "sentence_count": 100,
                    "associations": {
                        "plants": [["plants" + SEPARATOR + "grow" + SEPARATOR + "outside", 1]],
                    },
                    "transitions": {
                        "grow" + SEPARATOR + "outside": [[".", 1]],
                    },
                },
            }
        }
        self.assertEqual(
            generate_markov_reply(model, "plants", genre="all"),
            "Plants grow outside.",
        )

    def test_all_styles_prefers_the_strongest_retrieval_match(self):
        weak_prefix = "plants" + SEPARATOR + "are"
        strong_prefix = "plants" + SEPARATOR + "need"
        model = {
            "corpora": {
                "weak": {
                    "sentence_count": 100,
                    "associations": {
                        "plants": [[weak_prefix, 1]],
                    },
                    "transitions": {
                        weak_prefix: [["common", 1]],
                        "are" + SEPARATOR + "common": [[".", 1]],
                    },
                },
                "strong": {
                    "sentence_count": 100,
                    "associations": {
                        "plants": [[strong_prefix, 1]],
                        "sunlight": [[strong_prefix, 1]],
                    },
                    "transitions": {
                        strong_prefix: [["sunlight", 1]],
                        "need" + SEPARATOR + "sunlight": [[".", 1]],
                    },
                },
            }
        }
        # The old implementation selected the first eligible corpus at random,
        # even though the second corpus had evidence from two prompt terms.
        with patch("tinai.random.choice", side_effect=lambda options: options[0]):
            reply = generate_markov_reply(model, "plants sunlight", genre="all")
        self.assertEqual(reply, "Plants need sunlight.")

    def test_generation_tries_an_alternative_opening_when_first_chain_is_incomplete(self):
        broken = "broken" + SEPARATOR + "chain"
        complete = "hello" + SEPARATOR + "there"
        model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 100,
                    "associations": {"topic": [[broken, 1], [complete, 1]]},
                    "transitions": {complete: [[".", 1]]},
                }
            }
        }
        # First choose the broken opening, then the remaining complete opening.
        with patch("tinai.random.choices", side_effect=[[0], [0]]):
            reply = generate_markov_reply(model, "topic", genre="fiction")
        self.assertEqual(reply, "Hello there.")

    def test_generation_returns_none_when_seed_cannot_be_completed(self):
        prefix = "hello" + SEPARATOR + "there"
        model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 10,
                    "associations": {"hello": [[prefix, 1]]},
                    "transitions": {},
                }
            }
        }
        self.assertIsNone(generate_markov_reply(model, "hello", genre="fiction"))

    def test_generation_returns_none_when_transition_chain_stops_mid_sentence(self):
        prefix = "hello" + SEPARATOR + "there"
        model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 10,
                    "associations": {"hello": [[prefix, 1]]},
                    "transitions": {
                        prefix: [["are", 1]],
                    },
                }
            }
        }
        self.assertIsNone(generate_markov_reply(model, "hello", genre="fiction"))

    def test_unknown_prompt_does_not_fall_back_to_a_random_sentence(self):
        toy_model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 20,
                    "associations": {
                        "butter": [["butter" + SEPARATOR + "contains", 2]],
                    },
                    "transitions": {
                        START + SEPARATOR + START: [["butter", 1]],
                        "butter" + SEPARATOR + "contains": [[".", 1]],
                    },
                }
            }
        }
        self.assertEqual(
            generate_markov_reply(toy_model, prompt="hello", genre="fiction"),
            None,
        )


    def test_fourgram_context_prevents_the_hello_old_sinner_cross_sentence_splice(self):
        prefix = SEPARATOR.join(["hello", ",", "old", "chap"])
        comma_old = SEPARATOR.join([",", "old"])
        model = {
            "corpora": {
                "fiction": {
                    "sentence_count": 100,
                    "associations": {"hello": [[prefix, 1]]},
                    # The two-token model would choose "sinner" after ", old".
                    "transitions": {comma_old: [["sinner", 100]]},
                    # The exact three-token context belongs to "Hello, old chap."
                    "transitions_4gram": {
                        SEPARATOR.join([",", "old", "chap"]): [[".", 1]],
                        SEPARATOR.join(["covetous", ",", "old"]): [["sinner", 1]],
                        SEPARATOR.join([",", "old", "sinner"]): [["!", 1]],
                    },
                }
            }
        }
        self.assertEqual(
            generate_markov_reply(model, prompt="hello", genre="fiction"),
            "Hello, old chap.",
        )

    def test_training_records_three_token_contexts(self):
        fourgram = {}
        words, _ = add_book_counts(
            {},
            "Hello, old chap. He was a covetous, old sinner!",
            100,
            transitions_4gram=fourgram,
        )
        self.assertGreater(words, 0)
        self.assertIn(SEPARATOR.join(["hello", ",", "old"]), fourgram)
        self.assertIn(SEPARATOR.join([",", "old", "chap"]), fourgram)
        self.assertEqual(
            fourgram[SEPARATOR.join([",", "old", "chap"])].get(".", 0),
            1,
        )


class SentenceRetrievalTests(unittest.TestCase):
    @staticmethod
    def make_model(sentences):
        document_frequency = Counter()
        for sentence in sentences:
            document_frequency.update({
                token for token in tokenize(sentence)
                if token not in (".", "!", "?", ",", ";", ":")
            })
        return {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "corpora": {
                "test": {
                    "sentence_index": sentences,
                    "sentence_document_frequency": dict(document_frequency),
                }
            },
        }

    def test_plant_question_selects_complete_sentence_covering_all_content_words(self):
        model = self.make_model([
            "Why milk sours.",
            "Plants grow in rich soil.",
            "Plants need sunlight to grow.",
        ])
        self.assertEqual(
            generate_reply(model, "Why do plants need sunlight?", "all"),
            "Plants need sunlight to grow.",
        )

    def test_short_social_phrase_uses_phrase_overlap_not_one_common_word(self):
        model = self.make_model([
            "How do we show our insanity?",
            "How are you today?",
            "Are you going to the garden?",
        ])
        self.assertEqual(
            generate_reply(model, "How are you?", "all"),
            "How are you today?",
        )

    def test_greeting_prefers_a_short_complete_greeting_sentence(self):
        model = self.make_model([
            "Hello, old chap, you got to work, hey?",
            "Hello there!",
            "The children said hello before they entered the room.",
        ])
        self.assertEqual(generate_reply(model, "Hello", "all"), "Hello there!")

    def test_retrieval_returns_the_source_sentence_without_markov_splicing(self):
        source = "The river flows downhill because gravity pulls the water."
        model = self.make_model([
            source,
            "A mountain stream runs through the forest.",
        ])
        self.assertEqual(
            generate_reply(model, "Why does a river flow downhill?", "all"),
            source,
        )

    def test_low_coverage_prompt_does_not_return_an_unrelated_sentence(self):
        model = self.make_model([
            "Why milk sours.",
            "Plants grow in rich soil.",
        ])
        self.assertIsNone(
            generate_reply(model, "Why do plants need sunlight?", "all")
        )

    def test_max_words_limits_candidates_without_truncating_sentences(self):
        model = self.make_model([
            "Plants need sunlight to grow.",
            "Plants use sunlight.",
        ])
        self.assertEqual(
            generate_reply(model, "plants sunlight", "all", max_words=3),
            "Plants use sunlight.",
        )

    def test_selected_genre_is_respected(self):
        model = self.make_model(["Plants need sunlight to grow."])
        model["corpora"]["other"] = self.make_model(
            ["A river flows downhill."]
        )["corpora"]["test"]
        self.assertEqual(
            generate_reply(model, "plants sunlight", "test"),
            "Plants need sunlight to grow.",
        )
        self.assertIsNone(generate_reply(model, "river downhill", "test"))

    def test_sentence_ranker_reports_relevance_scores_in_descending_order(self):
        corpus = self.make_model([
            "Plants need sunlight to grow.",
            "Plants grow in soil.",
            "Milk sours quickly.",
        ])["corpora"]["test"]
        ranked = rank_sentence_candidates(
            corpus, tokenize("plants need sunlight")
        )
        self.assertTrue(ranked)
        self.assertGreaterEqual(ranked[0][0], ranked[-1][0])


if __name__ == "__main__":
    unittest.main()
