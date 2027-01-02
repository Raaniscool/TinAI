import gzip
import json
import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.prepare_oasst import prepare_oasst, read_messages


def record(message_id, parent_id, role, text, tree="tree-1", **extra):
    value = {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree,
        "role": role,
        "lang": "en",
        "text": text,
        "deleted": False,
        "synthetic": False,
        "review_result": True if role == "assistant" else None,
    }
    value.update(extra)
    return value


class OASSTPreparationTests(unittest.TestCase):
    def _write(self, path, records):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for item in records:
                handle.write(json.dumps(item) + "\\n")

    def _read_all(self, output):
        return [
            item
            for split in ("train", "validation", "test")
            for item in (
                json.loads(line)
                for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            )
        ]

    def test_builds_multiturn_context_and_keeps_assistant_target(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "messages.jsonl.gz"
            output = Path(folder) / "out"
            rows = [
                record("u1", None, "prompter", "What is a lake?"),
                record("a1", "u1", "assistant", "A lake is inland water."),
                record("u2", "a1", "prompter", "How is it different from an ocean?"),
                record("a2", "u2", "assistant", "An ocean is much larger and salty."),
            ]
            for index in range(120):
                tree = f"extra-{index}"
                rows.extend([
                    record(f"eu-{index}", None, "prompter", f"Extra question {index}?", tree),
                    record(f"ea-{index}", f"eu-{index}", "assistant", f"Extra answer {index}.", tree),
                ])
            self._write(source, rows)
            report = prepare_oasst(source, output)
            saved = self._read_all(output)
            self.assertEqual(sum(report["split_examples"].values()), len(saved))
            latest = next(item for item in saved if item["document_id"] == "a2")
            self.assertIn("<|user|>\\nWhat is a lake?", latest["text"])
            self.assertIn("<|assistant|>\\nA lake is inland water.", latest["text"])
            self.assertTrue(latest["text"].endswith("<|end|>"))

    def test_tree_split_is_stable_and_never_leaks_sibling_turns(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "messages.jsonl.gz"
            output = Path(folder) / "out"
            rows = []
            for index in range(120):
                tree = f"tree-{index}"
                user = record(f"u-{index}", None, "prompter", f"Question {index}?", tree)
                assistant = record(f"a-{index}", f"u-{index}", "assistant", f"Answer {index}.", tree)
                rows.extend([user, assistant])
            self._write(source, rows)
            report = prepare_oasst(source, output)
            self.assertEqual(report["cross_split_tree_leaks"], 0)
            manifest = json.loads((output / "dataset_manifest.json").read_text())
            self.assertEqual(manifest["cross_split_tree_leaks"], 0)
            self.assertEqual(
                {name: len((output / f"{name}.jsonl").read_text().splitlines())
                 for name in ("train", "validation", "test")},
                report["split_examples"],
            )

    def test_excludes_unreviewed_synthetic_deleted_and_non_english_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "messages.jsonl.gz"
            output = Path(folder) / "out"
            rows = [
                record("u1", None, "prompter", "Question one?", "t1"),
                record("a1", "u1", "assistant", "Good answer.", "t1"),
                record("u2", None, "prompter", "Question two?", "t2"),
                record("a2", "u2", "assistant", "Unreviewed.", "t2", review_result=False),
                record("u3", None, "prompter", "Question three?", "t3"),
                record("a3", "u3", "assistant", "Synthetic.", "t3", synthetic=True),
                record("u4", None, "prompter", "Question four?", "t4"),
                record("a4", "u4", "assistant", "Deleted.", "t4", deleted=True),
                record("u5", None, "prompter", "Pregunta cinco?", "t5"),
                record("a5", "u5", "assistant", "Respuesta.", "t5", lang="es"),
            ]
            for index in range(120):
                tree = f"extra-{index}"
                rows.extend([
                    record(f"eu-{index}", None, "prompter", f"Extra question {index}?", tree),
                    record(f"ea-{index}", f"eu-{index}", "assistant", f"Extra answer {index}.", tree),
                ])
            self._write(source, rows)
            report = prepare_oasst(source, output)
            self.assertEqual(report["counts"]["eligible_assistant_messages"], 121)
            self.assertEqual(report["counts"]["messages_seen"], len(rows))

    def test_rejects_odd_context_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "messages.jsonl.gz"
            self._write(source, [
                record("u", None, "prompter", "Question?", "t"),
                record("a", "u", "assistant", "Answer.", "t"),
            ])
            with self.assertRaisesRegex(ValueError, "even integer"):
                prepare_oasst(source, Path(folder) / "out", max_context_messages=7)

    def test_rejects_duplicate_message_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "messages.jsonl.gz"
            self._write(source, [
                record("u", None, "prompter", "Question?", "t"),
                record("u", None, "prompter", "Question again?", "t"),
            ])
            with self.assertRaisesRegex(ValueError, "Duplicate message_id"):
                read_messages(source)


if __name__ == "__main__":
    unittest.main()
