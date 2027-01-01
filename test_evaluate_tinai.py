import unittest

from evaluate_tinai import EXPECTED_PROMPT_COUNT, evaluate_model, parse_evaluation_prompts
from train import tokenize


class EvaluationRunnerTests(unittest.TestCase):
    def test_parser_extracts_only_the_numbered_prompt_section(self):
        markdown = """
1. Do not collect this instruction number.

## 1. Casual conversation

1. Hello.
2. How are you?

## Simple output scoring

1. This is a scoring row, not a prompt.
"""
        self.assertEqual(parse_evaluation_prompts(markdown), ["Hello.", "How are you?"])

    def test_real_evaluation_file_contains_exactly_thirty_prompts(self):
        from evaluate_tinai import DEFAULT_PROMPTS_PATH

        prompts = parse_evaluation_prompts(
            DEFAULT_PROMPTS_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(len(prompts), EXPECTED_PROMPT_COUNT)

    def test_evaluation_records_no_match_without_fabricating_an_answer(self):
        model = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "summary": {"training_words": 10, "retrieval_sentences": 1},
            "corpora": {"fiction": {"sentence_index": [], "sentence_document_frequency": {}}},
        }
        report = evaluate_model(model, ["An unknown topic."], max_words=48)
        self.assertEqual(report["response_count"], 0)
        self.assertEqual(report["no_match_count"], 1)
        self.assertIsNone(report["results"][0]["response"])
        self.assertIsNone(report["automatic_relevance_score"])

    def test_evaluation_records_exact_retrieved_source_sentence(self):
        source = "Plants need sunlight to grow."
        model = {
            "format_version": 4,
            "model_type": "sentence_retrieval_with_fourgram_markov_baseline",
            "summary": {},
            "corpora": {
                "science": {
                    "sentence_index": [source],
                    "sentence_document_frequency": {
                        "plants": 1,
                        "need": 1,
                        "sunlight": 1,
                        "to": 1,
                        "grow": 1,
                    },
                }
            },
        }
        report = evaluate_model(model, ["Why do plants need sunlight?"])
        result = report["results"][0]
        self.assertEqual(result["response"], source)
        self.assertEqual(result["result"], "retrieved_sentence")
        self.assertEqual(result["response_word_count"], 5)
        self.assertEqual(report["response_count"], 1)


if __name__ == "__main__":
    unittest.main()
