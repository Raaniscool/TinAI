import argparse
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.small_lm.data import (
    Document,
    load_documents,
    prepare_dataset,
    split_documents,
)
from experiments.small_lm.audit_data import audit_dataset
from experiments.small_lm.train import DocumentBlockDataset, train_model
from experiments.small_lm.train_tokenizer import train_tokenizer
from experiments.small_lm.model import ModelConfig, TinyGPT, parameter_count, torch
from experiments.small_lm.evaluate import read_numbered_prompts
try:
    from tokenizers import Tokenizer as _Tokenizer
except ImportError:
    _Tokenizer = None

try:
    from tokenizers import Tokenizer as _Tokenizer
except ImportError:
    _Tokenizer = None



class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def encode(self, text):
        # Deterministic test-only mapping, not a production tokenizer.
        return FakeEncoding([10 + (ord(word[0]) % 20) for word in text.split()[:8]])


class DataPreparationTests(unittest.TestCase):
    def test_line_mode_creates_independent_documents_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.txt"
            second = Path(folder) / "second.txt"
            first.write_text("Alpha sentence.\nBeta sentence.\n", encoding="utf-8")
            second.write_text("Alpha sentence.\nGamma sentence.\n", encoding="utf-8")
            documents, stats = load_documents([first, second], mode="line")
            self.assertEqual(len(documents), 3)
            self.assertEqual(stats["exact_duplicates_removed"], 1)
            self.assertEqual({item.text for item in documents}, {
                "Alpha sentence.", "Beta sentence.", "Gamma sentence."
            })

    def test_gutenberg_wrappers_are_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(
                "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
                "A real sentence is kept.\n"
                "A second sentence is retained.\n"
                "A third sentence is also retained.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***",
                encoding="utf-8",
            )
            docs, _ = load_documents([path], mode="line")
            self.assertEqual(
                [item.text for item in docs],
                [
                    "A real sentence is kept.",
                    "A second sentence is retained.",
                    "A third sentence is also retained.",
                ],
            )

    def test_minimum_one_character_keeps_single_letter_utterances(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "speech.txt"
            path.write_text("I\na\nNo\n", encoding="utf-8")
            documents, stats = load_documents(
                [path], mode="line", min_characters=1
            )
            self.assertEqual([item.text for item in documents], ["I", "a", "No"])
            self.assertEqual(stats["short_documents_removed"], 0)

    def test_split_is_deterministic_and_has_no_document_overlap(self):
        docs = [
            Document(f"id-{i}", "source.txt", f"Document number {i} contains enough text.")
            for i in range(100)
        ]
        first = split_documents(docs, seed=21)
        second = split_documents(docs, seed=21)
        self.assertEqual(
            {name: [doc.document_id for doc in items] for name, items in first.items()},
            {name: [doc.document_id for doc in items] for name, items in second.items()},
        )
        sets = [{doc.document_id for doc in items} for items in first.values()]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(sum(map(len, first.values())), len(docs))

    def test_source_split_holds_out_entire_source_files(self):
        docs = [
            Document(f"{source}-{line}", f"{source}.txt", f"Unique text from {source} line {line}.")
            for source in range(6)
            for line in range(10)
        ]
        first = split_documents(docs, seed=31, strategy="source")
        second = split_documents(docs, seed=31, strategy="source")
        self.assertEqual(
            {name: [doc.document_id for doc in items] for name, items in first.items()},
            {name: [doc.document_id for doc in items] for name, items in second.items()},
        )
        memberships = {}
        for split_name, items in first.items():
            for document in items:
                memberships.setdefault(document.source, set()).add(split_name)
        self.assertTrue(all(len(splits) == 1 for splits in memberships.values()))
        self.assertEqual(set(memberships), {f"{source}.txt" for source in range(6)})

    def test_source_split_requires_three_distinct_sources(self):
        docs = [
            Document(str(index), "one.txt", f"One {index}.")
            for index in range(3)
        ]
        with self.assertRaisesRegex(ValueError, "three distinct source"):
            split_documents(docs, strategy="source")

    def test_sequential_split_uses_contiguous_source_ranges(self):
        docs = [
            Document(f"{source}-{index}", source, f"Text {source} {index}.", index)
            for source in ("alpha.txt", "beta.txt")
            for index in range(100)
        ]
        splits = split_documents(docs, strategy="sequential")
        expected = {
            "train": list(range(90)),
            "validation": list(range(90, 95)),
            "test": list(range(95, 100)),
        }
        for split_name, items in splits.items():
            self.assertEqual(
                {source: [item.source_index for item in items if item.source == source]
                 for source in ("alpha.txt", "beta.txt")},
                {"alpha.txt": expected[split_name], "beta.txt": expected[split_name]},
            )
        ids = [{item.document_id for item in items} for items in splits.values()]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse(ids[0] & ids[2])
        self.assertFalse(ids[1] & ids[2])

    def test_existing_evaluation_file_contains_exactly_30_prompts(self):
        root = Path(__file__).resolve().parent
        prompts = read_numbered_prompts(root / "EVALUATION_PROMPTS.md")
        self.assertEqual(len(prompts), 30)
        self.assertEqual([item["number"] for item in prompts], list(range(1, 31)))

    def test_prepare_dataset_writes_manifest_and_all_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            output = Path(folder) / "processed"
            source.write_text("\n".join(
                f"Line {i} contains a distinct sample sentence." for i in range(90)
            ), encoding="utf-8")
            manifest = prepare_dataset([source], output, mode="line")
            self.assertEqual(manifest["split_documents"]["train"] +
                             manifest["split_documents"]["validation"] +
                             manifest["split_documents"]["test"], 90)
            self.assertTrue((output / "train.jsonl").exists())
            self.assertTrue((output / "validation.jsonl").exists())
            self.assertTrue((output / "test.jsonl").exists())
            saved = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["format_version"], 1)
            self.assertEqual(saved["split_strategy"], "document")


class DatasetAuditTests(unittest.TestCase):
    def _write_split(self, root, name, records):
        path = root / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def test_source_holdout_audit_passes_without_printing_raw_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split, source in (
                ("train", "books.txt"),
                ("validation", "spoken.txt"),
                ("test", "wiki.txt"),
            ):
                self._write_split(root, split, [{
                    "document_id": split,
                    "source": source,
                    "text": f"Unique text for the {split} dataset.",
                }])
            (root / "dataset_manifest.json").write_text(
                json.dumps({"split_strategy": "source"}), encoding="utf-8"
            )
            report = audit_dataset(root)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["source_overlap"], [])
            self.assertEqual(report["duplicate_normalized_text_records"], 0)
            self.assertEqual(report["splits"]["train"]["documents"], 1)

    def test_audit_detects_cross_split_duplicates_and_source_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            repeated = "This exact document appears in multiple splits."
            self._write_split(root, "train", [{
                "document_id": "shared-id",
                "source": "same-source.txt",
                "text": repeated,
            }])
            self._write_split(root, "validation", [{
                "document_id": "shared-id",
                "source": "same-source.txt",
                "text": repeated,
            }])
            self._write_split(root, "test", [{
                "document_id": "test-id",
                "source": "test-source.txt",
                "text": "A separate held out record.",
            }])
            (root / "dataset_manifest.json").write_text(
                json.dumps({"split_strategy": "source"}), encoding="utf-8"
            )
            report = audit_dataset(root)
            self.assertEqual(report["status"], "warnings")
            self.assertEqual(report["duplicate_document_ids"], 1)
            self.assertEqual(report["duplicate_normalized_text_records"], 1)
            self.assertEqual(report["cross_split_duplicate_text_records"], 1)
            self.assertEqual(report["source_overlap"], ["same-source.txt"])
            self.assertGreaterEqual(len(report["issues"]), 3)

    def test_sequential_audit_checks_source_order_across_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split, indices in (
                ("train", [0, 1, 2]),
                ("validation", [6, 7]),
                ("test", [9, 10]),
            ):
                self._write_split(root, split, [{
                    "document_id": f"{split}-{index}",
                    "source": "book.txt",
                    "source_index": index,
                    "text": f"Unique record from book number {index}.",
                } for index in indices])
            (root / "dataset_manifest.json").write_text(
                json.dumps({"split_strategy": "sequential"}), encoding="utf-8"
            )
            report = audit_dataset(root)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(
                report["splits"]["train"]["source_index_ranges"]["book.txt"]["maximum"], 2
            )
            self.assertEqual(
                report["splits"]["validation"]["source_index_ranges"]["book.txt"]["minimum"], 6
            )


@unittest.skipIf(torch is None, "PyTorch is an optional experiment dependency")
class ModelAndDatasetTests(unittest.TestCase):
    def test_model_parameter_count_and_output_shape(self):
        torch.manual_seed(3)
        config = ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=4, n_embd=32)
        model = TinyGPT(config)
        output = model(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
        self.assertEqual(tuple(output.shape), (1, 4, 300))
        self.assertLess(parameter_count(model), 100_000)

    def test_initial_research_configuration_has_expected_parameter_count(self):
        config = ModelConfig(vocab_size=2048)
        model = TinyGPT(config)
        self.assertEqual(parameter_count(model), 691_712)

    def test_10m_experiment_configuration_has_exact_parameter_count(self):
        config = ModelConfig(
            vocab_size=8192,
            block_size=512,
            n_layer=10,
            n_head=8,
            n_embd=256,
            dropout=0.05,
        )
        model = TinyGPT(config)
        self.assertEqual(parameter_count(model), 10_126_336)
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

    def test_minimum_generation_length_suppresses_early_eos(self):
        config = ModelConfig(
            vocab_size=16, block_size=8, n_layer=1, n_head=1, n_embd=8, dropout=0.0
        )
        model = TinyGPT(config)
        def force_eos(input_ids):
            logits = torch.zeros(
                input_ids.shape[0], input_ids.shape[1], config.vocab_size
            )
            logits[:, :, 3] = 100.0
            return logits
        model.forward = force_eos
        output = model.generate(
            torch.tensor([[2]], dtype=torch.long),
            max_new_tokens=4,
            min_new_tokens=2,
            temperature=1.0,
            top_k=1,
            eos_token_id=3,
            forbidden_token_ids=[0, 1, 2],
        )[0].tolist()
        generated = output[1:]
        self.assertEqual(len(generated), 3)
        self.assertNotIn(3, generated[:2])
        self.assertEqual(generated[2], 3)

    def test_future_tokens_do_not_change_previous_logits(self):
        torch.manual_seed(4)
        config = ModelConfig(
            vocab_size=300, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0
        )
        model = TinyGPT(config).eval()
        first = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        changed_future = torch.tensor([[1, 2, 99, 88]], dtype=torch.long)
        with torch.inference_mode():
            logits_a = model(first)
            logits_b = model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6))

    def test_dataset_blocks_never_join_two_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            records = [
                {"document_id": "a", "source": "a.txt", "text": "first"},
                {"document_id": "b", "source": "b.txt", "text": "second"},
            ]
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            dataset = DocumentBlockDataset(
                path, FakeTokenizer(), sequence_length=8,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            self.assertEqual(len(dataset), 2)
            _, target_a = dataset[0]
            _, target_b = dataset[1]
            self.assertEqual(int(target_a[1]), 2)
            self.assertEqual(int(target_b[1]), 2)

    def test_dataset_packs_adjacent_records_within_each_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            records = [
                {"document_id": "a", "source": "same.txt", "source_index": 0, "text": "first"},
                {"document_id": "b", "source": "same.txt", "source_index": 1, "text": "second"},
            ]
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            dataset = DocumentBlockDataset(
                path, FakeTokenizer(), sequence_length=5,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.valid_target_tokens, 5)
            self.assertEqual(dataset.padding_slots, 0)
            inputs, targets = dataset[0]
            self.assertEqual(int(targets[1]), 2)
            self.assertEqual(int(targets[2]), 1)
            self.assertEqual(int(targets[4]), 2)
            self.assertEqual(int(inputs[3]), 1)



@unittest.skipIf(
    torch is None or _Tokenizer is None,
    "PyTorch and tokenizers are optional experiment dependencies",
)
class ResumablePretrainingTests(unittest.TestCase):
    def test_pretraining_checkpoint_restores_optimizer_and_validates_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            tokenizer_dir = root / "tokenizer"
            first_output = root / "first"
            second_output = root / "second"

            template = (
                "Language models learn patterns from sentences. "
                "A useful training example contains words, punctuation, and context. "
                "The model predicts the next token from the words that came before it. "
            )
            train_records = [
                {
                    "document_id": f"train-{index}",
                    "source": "training-source",
                    "text": template * 5 + f"This training document has number {index}.",
                }
                for index in range(18)
            ]
            validation_records = [
                {
                    "document_id": f"validation-{index}",
                    "source": "validation-source",
                    "text": template * 4 + f"This validation document has number {index}.",
                }
                for index in range(6)
            ]
            train_path.write_text(
                "".join(json.dumps(item) + "\\n" for item in train_records),
                encoding="utf-8",
            )
            validation_path.write_text(
                "".join(json.dumps(item) + "\\n" for item in validation_records),
                encoding="utf-8",
            )
            tokenizer_metadata = train_tokenizer(
                train_path, tokenizer_dir, vocab_size=512, min_frequency=1
            )
            self.assertGreaterEqual(tokenizer_metadata["vocab_size"], 260)

            def make_args(output_dir, init_checkpoint=None):
                return argparse.Namespace(
                    train=str(train_path),
                    validation=str(validation_path),
                    tokenizer=str(tokenizer_dir / "tokenizer.json"),
                    init_checkpoint=(
                        str(init_checkpoint) if init_checkpoint is not None else None
                    ),
                    output_dir=str(output_dir),
                    max_steps=2 if init_checkpoint is None else 1,
                    batch_size=1,
                    sequence_length=16,
                    layers=1,
                    heads=4,
                    width=16,
                    dropout=0.0,
                    learning_rate=1e-3,
                    weight_decay=0.0,
                    threads=1,
                    seed=23,
                    eval_interval=1,
                    eval_batches=1,
                    limit_train_documents=None,
                    limit_validation_documents=None,
                )

            first_metrics = train_model(make_args(first_output))
            first_checkpoint_path = first_output / "model.pt"
            first_checkpoint = torch.load(
                first_checkpoint_path, map_location="cpu", weights_only=True
            )
            self.assertEqual(first_metrics["steps_completed_total"], 2)
            self.assertIn("optimizer_state_dict", first_checkpoint)
            self.assertTrue(first_checkpoint["optimizer_state_dict"]["state"])

            second_metrics = train_model(
                make_args(second_output, first_checkpoint_path)
            )
            second_checkpoint = torch.load(
                second_output / "model.pt", map_location="cpu", weights_only=True
            )
            self.assertTrue(second_metrics["initialized_from_checkpoint"])
            self.assertEqual(second_metrics["steps_completed_before_run"], 2)
            self.assertEqual(second_metrics["steps_completed_total"], 3)
            self.assertEqual(
                second_metrics["tokens_seen_before_run"], first_metrics["tokens_seen"]
            )
            self.assertEqual(
                second_metrics["tokens_seen_total"],
                first_metrics["tokens_seen"] + second_metrics["tokens_seen"],
            )
            self.assertEqual(
                second_checkpoint["training_state"]["completed_steps"], 3
            )
            optimizer_steps = [
                int(state["step"].item())
                for state in second_checkpoint["optimizer_state_dict"]["state"].values()
                if "step" in state
            ]
            self.assertTrue(optimizer_steps)
            self.assertEqual(max(optimizer_steps), 3)

            changed_tokenizer = root / "different-tokenizer"
            alternate_train_path = root / "alternate-train.jsonl"
            alternate_records = [
                {
                    "document_id": f"alternate-{index}",
                    "source": "alternate-source",
                    "text": (
                        "Astronomy and biology describe different parts of nature. "
                        "Zebras, galaxies, ocean currents, and scientific discoveries "
                        f"appear in alternate example {index}."
                    ) * 12,
                }
                for index in range(18)
            ]
            alternate_train_path.write_text(
                "".join(json.dumps(item) + "\n" for item in alternate_records),
                encoding="utf-8",
            )
            train_tokenizer(
                alternate_train_path, changed_tokenizer,
                vocab_size=512, min_frequency=1
            )
            bad_args = make_args(root / "bad-resume", second_output / "model.pt")
            bad_args.tokenizer = str(changed_tokenizer / "tokenizer.json")
            with self.assertRaisesRegex(ValueError, "different tokenizer"):
                train_model(bad_args)


@unittest.skipIf(
    torch is None or _Tokenizer is None,
    "PyTorch and tokenizers are optional experiment dependencies",
)
class ResumablePretrainingTests(unittest.TestCase):
    def test_pretraining_checkpoint_restores_optimizer_and_validates_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            tokenizer_dir = root / "tokenizer"
            first_output = root / "first"
            second_output = root / "second"

            template = (
                "Language models learn patterns from sentences. "
                "A useful training example contains words, punctuation, and context. "
                "The model predicts the next token from the words that came before it. "
            )
            train_records = [
                {
                    "document_id": f"train-{index}",
                    "source": "training-source",
                    "text": template * 5 + f"This training document has number {index}.",
                }
                for index in range(18)
            ]
            validation_records = [
                {
                    "document_id": f"validation-{index}",
                    "source": "validation-source",
                    "text": template * 4 + f"This validation document has number {index}.",
                }
                for index in range(6)
            ]
            train_path.write_text(
                "".join(json.dumps(item) + "\n" for item in train_records),
                encoding="utf-8",
            )
            validation_path.write_text(
                "".join(json.dumps(item) + "\n" for item in validation_records),
                encoding="utf-8",
            )
            tokenizer_metadata = train_tokenizer(
                train_path, tokenizer_dir, vocab_size=512, min_frequency=1
            )
            self.assertGreaterEqual(tokenizer_metadata["vocab_size"], 260)

            def make_args(output_dir, init_checkpoint=None):
                return argparse.Namespace(
                    train=str(train_path),
                    validation=str(validation_path),
                    tokenizer=str(tokenizer_dir / "tokenizer.json"),
                    init_checkpoint=(
                        str(init_checkpoint) if init_checkpoint is not None else None
                    ),
                    output_dir=str(output_dir),
                    max_steps=2 if init_checkpoint is None else 1,
                    batch_size=1,
                    sequence_length=16,
                    layers=1,
                    heads=4,
                    width=16,
                    dropout=0.0,
                    learning_rate=1e-3,
                    weight_decay=0.0,
                    threads=1,
                    seed=23,
                    eval_interval=1,
                    eval_batches=1,
                    limit_train_documents=None,
                    limit_validation_documents=None,
                )

            first_metrics = train_model(make_args(first_output))
            first_checkpoint_path = first_output / "model.pt"
            first_checkpoint = torch.load(
                first_checkpoint_path, map_location="cpu", weights_only=True
            )
            self.assertEqual(first_metrics["steps_completed_total"], 2)
            self.assertIn("optimizer_state_dict", first_checkpoint)
            self.assertTrue(first_checkpoint["optimizer_state_dict"]["state"])

            second_metrics = train_model(
                make_args(second_output, first_checkpoint_path)
            )
            second_checkpoint = torch.load(
                second_output / "model.pt", map_location="cpu", weights_only=True
            )
            self.assertTrue(second_metrics["initialized_from_checkpoint"])
            self.assertEqual(second_metrics["steps_completed_before_run"], 2)
            self.assertEqual(second_metrics["steps_completed_total"], 3)
            self.assertEqual(
                second_metrics["tokens_seen_before_run"], first_metrics["tokens_seen"]
            )
            self.assertEqual(
                second_metrics["tokens_seen_total"],
                first_metrics["tokens_seen"] + second_metrics["tokens_seen"],
            )
            self.assertEqual(
                second_checkpoint["training_state"]["completed_steps"], 3
            )
            optimizer_steps = [
                int(state["step"].item())
                for state in second_checkpoint["optimizer_state_dict"]["state"].values()
                if "step" in state
            ]
            self.assertTrue(optimizer_steps)
            self.assertEqual(max(optimizer_steps), 3)

            changed_tokenizer = root / "different-tokenizer"
            alternate_train_path = root / "alternate-train.jsonl"
            alternate_records = [
                {
                    "document_id": f"alternate-{index}",
                    "source": "alternate-source",
                    "text": (
                        "Astronomy, ecology, mathematics, and history explore "
                        "different subjects. Galaxies, forests, rivers, equations, "
                        f"and historical records appear in example {index}."
                    ) * 16,
                }
                for index in range(18)
            ]
            alternate_train_path.write_text(
                "".join(json.dumps(item) + "\n" for item in alternate_records),
                encoding="utf-8",
            )
            alternate_metadata = train_tokenizer(
                alternate_train_path, changed_tokenizer,
                vocab_size=512, min_frequency=1
            )
            self.assertGreaterEqual(alternate_metadata["vocab_size"], 260)
            bad_args = make_args(root / "bad-resume", second_output / "model.pt")
            bad_args.tokenizer = str(changed_tokenizer / "tokenizer.json")
            with self.assertRaisesRegex(ValueError, "different tokenizer"):
                train_model(bad_args)

if __name__ == "__main__":
    unittest.main()
