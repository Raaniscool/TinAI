import json
import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.train_chat import AssistantOnlyDataset, torch


class Encoding:
    def __init__(self, ids):
        self.ids = ids


class CharacterTokenizer:
    def encode(self, text):
        return Encoding([ord(char) + 3 for char in text])


class ChatTrainingDatasetTests(unittest.TestCase):
    def _write(self, path, messages):
        record = {
            "document_id": "example-1",
            "source": "oasst1",
            "tree_id": "tree-1",
            "messages": messages,
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    def test_only_assistant_content_and_end_token_are_supervised(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.jsonl"
            self._write(path, [
                {"role": "user", "text": "Question?"},
                {"role": "assistant", "text": "Answer."},
            ])
            dataset = AssistantOnlyDataset(
                path, CharacterTokenizer(), sequence_length=128,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            labels = [value for value in dataset.target_tokens if value != -100]
            expected = [ord(char) + 3 for char in "Answer."] + [2]
            self.assertEqual(labels, expected)
            self.assertEqual(dataset.supervised_tokens, len(expected))
            self.assertEqual(len(dataset), 1)

    def test_masks_user_text_and_assistant_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.jsonl"
            self._write(path, [
                {"role": "user", "text": "Do not train on this prompt."},
                {"role": "assistant", "text": "Train on this answer."},
            ])
            dataset = AssistantOnlyDataset(
                path, CharacterTokenizer(), sequence_length=128,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            self.assertEqual(
                dataset.supervised_tokens,
                len("Train on this answer.") + 1,
            )
            self.assertGreater(dataset.total_tokens, dataset.supervised_tokens)

    def test_supports_multiple_alternating_turns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.jsonl"
            self._write(path, [
                {"role": "user", "text": "First question."},
                {"role": "assistant", "text": "First answer."},
                {"role": "user", "text": "Follow-up."},
                {"role": "assistant", "text": "Second answer."},
            ])
            dataset = AssistantOnlyDataset(
                path, CharacterTokenizer(), sequence_length=128,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            self.assertEqual(
                dataset.supervised_tokens,
                len("First answer.") + len("Second answer.") + 2,
            )

    @unittest.skipIf(torch is None, "PyTorch is optional in data-only environments")
    def test_dataset_item_returns_fixed_length_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.jsonl"
            self._write(path, [
                {"role": "user", "text": "Question?"},
                {"role": "assistant", "text": "Answer."},
            ])
            dataset = AssistantOnlyDataset(
                path, CharacterTokenizer(), sequence_length=32,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            inputs, targets = dataset[0]
            self.assertEqual(tuple(inputs.shape), (32,))
            self.assertEqual(tuple(targets.shape), (32,))
            self.assertTrue(bool(targets.ne(-100).any()))

    def test_rejects_non_alternating_roles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.jsonl"
            self._write(path, [
                {"role": "user", "text": "Question one."},
                {"role": "user", "text": "Question two."},
            ])
            with self.assertRaisesRegex(ValueError, "alternating"):
                AssistantOnlyDataset(
                    path, CharacterTokenizer(), sequence_length=128,
                    bos_token_id=1, eos_token_id=2, pad_token_id=0,
                )


if __name__ == "__main__":
    unittest.main()
