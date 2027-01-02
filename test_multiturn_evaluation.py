import json
import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.evaluate_dialogues import (
    read_dialogues, render_history, clean_response, context_window_diagnostics,
)


ROOT = Path(__file__).resolve().parent


class MultiTurnEvaluationTests(unittest.TestCase):
    def test_dialogue_set_has_unique_valid_scenarios(self):
        dialogues = read_dialogues(ROOT / "MULTITURN_EVALUATION.json")
        self.assertEqual(len(dialogues), 12)
        self.assertEqual(len({item["id"] for item in dialogues}), 12)
        self.assertGreaterEqual(sum(len(item["turns"]) for item in dialogues), 24)

    def test_history_contains_prior_user_and_assistant_turns(self):
        history = [("user", "My project is Skyforge."), ("assistant", "Got it.")]
        prompt = render_history(history, "What is my project called?")
        self.assertIn("<|user|>\nMy project is Skyforge.", prompt)
        self.assertIn("<|assistant|>\nGot it.", prompt)
        self.assertTrue(prompt.endswith("<|user|>\nWhat is my project called?\n<|assistant|>\n"))

    def test_clean_response_stops_at_next_role_marker(self):
        self.assertEqual(clean_response("Answer here\n<|user|>\nextra"), "Answer here")
        self.assertEqual(clean_response("Answer here"), "Answer here")


    def test_context_diagnostics_flags_left_truncation(self):
        class Encoded:
            ids = list(range(8))

        class StubTokenizer:
            def encode(self, _text):
                return Encoded()

        result = context_window_diagnostics("some prompt", StubTokenizer(), block_size=5)
        self.assertEqual(result["prompt_tokens"], 9)  # Eight prompt tokens plus BOS.
        self.assertEqual(result["window_tokens"], 5)
        self.assertEqual(result["prompt_tokens_dropped_from_left"], 4)
        self.assertTrue(result["truncated"])

    def test_context_diagnostics_keeps_short_prompt(self):
        class Encoded:
            ids = [1, 2, 3]

        class StubTokenizer:
            def encode(self, _text):
                return Encoded()

        result = context_window_diagnostics("short", StubTokenizer(), block_size=8)
        self.assertEqual(result["prompt_tokens_dropped_from_left"], 0)
        self.assertFalse(result["truncated"])

    def test_duplicate_dialogue_ids_are_rejected(self):
        payload = {"format_version": 1, "dialogues": [
            {"id": "same", "turns": [{"user": "a", "checks": ["x"]}, {"user": "b", "checks": ["y"]}]},
            {"id": "same", "turns": [{"user": "c", "checks": ["z"]}, {"user": "d", "checks": ["w"]}]},
        ]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogues.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_dialogues(path)


if __name__ == "__main__":
    unittest.main()
