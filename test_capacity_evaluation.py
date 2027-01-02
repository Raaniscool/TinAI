from pathlib import Path
import unittest

from experiments.small_lm.evaluate import read_numbered_prompts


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


if __name__ == "__main__":
    unittest.main()
