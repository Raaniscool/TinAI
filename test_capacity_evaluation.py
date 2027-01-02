from pathlib import Path
import unittest

from experiments.small_lm.evaluate import read_numbered_prompts
from experiments.small_lm.evaluate_test import count_assistant_utf8_bytes


ROOT = Path(__file__).resolve().parent


class CapacityEvaluationPromptTests(unittest.TestCase):
    def test_capacity_prompt_set_has_30_unique_numbered_prompts(self):
        prompts = read_numbered_prompts(ROOT / "CAPACITY_EVALUATION_PROMPTS.md")
        self.assertEqual(len(prompts), 30)
        self.assertEqual([item["number"] for item in prompts], list(range(1, 31)))
        self.assertTrue(all(str(item["prompt"]).strip() for item in prompts))

    def test_capacity_prompts_are_distinct_from_existing_development_prompts(self):
        capacity = {
            str(item["prompt"]).casefold()
            for item in read_numbered_prompts(ROOT / "CAPACITY_EVALUATION_PROMPTS.md")
        }
        development = {
            str(item["prompt"]).casefold()
            for item in read_numbered_prompts(ROOT / "EVALUATION_PROMPTS.md")
        }
        self.assertEqual(len(capacity), 30)
        self.assertTrue(capacity.isdisjoint(development))

    def test_heldout_assistant_byte_count_uses_utf8_bytes(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            record = {
                "messages": [
                    {"role": "user", "text": "hello"},
                    {"role": "assistant", "text": "café"},
                    {"role": "user", "text": "again"},
                    {"role": "assistant", "text": "OK"},
                ]
            }
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(count_assistant_utf8_bytes(path), 7)


if __name__ == "__main__":
    unittest.main()
